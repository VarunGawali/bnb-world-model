"""
CPU test 4 step 2, Stage A — recursive application of one-step-trained heads
(results/latent_corr/multistep_preregistration.md).

  python tools/latent_corr_multistep.py fit  --heads checkpoints/latent_corr/heads_step2.pt
  python tools/latent_corr_multistep.py eval --heads checkpoints/latent_corr/heads_step2.pt \
        --out results/latent_corr/step2_stageA.json
"""
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from tools.latent_corr_fit import (Arm, G, Direct, batch, fit, load, seg_logsoftmax,
                                   CKPT, DATA, OCOLS, FIT, DEV, PHASE_A)

KS = (1, 2, 4, 8, 16)
CFG = {"B": ("G", "copy", "kl", 1.0, 0.1), "C": ("G", "dyn", "kl", 2.0, 0.1), "A": ("direct", None, "kl", 1.0, 0.0)}
D_T, D_LAM = 2.0, 0.1
NSEEDS = 3


class Trans(nn.Module):
    """From-scratch per-row transition: h + MLP([h, a, dir]) (zero-init output)."""
    def __init__(self, H, hid=128):
        super().__init__()
        self.l1 = nn.Linear(2 * H + 1, hid); self.l2 = nn.Linear(hid, H)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, h, a, d):
        x = torch.cat([h, a.expand_as(h) if a.dim() == 1 or a.size(0) == 1 else a,
                       d.expand(h.size(0), 1) if d.numel() == 1 else d], -1)
        return h + self.l2(Fn.gelu(self.l1(x)))


class ArmD(Arm):
    def __init__(self, policy, H, nf, seed):
        super().__init__("G", "copy", "kl", D_T, D_LAM, policy, H, nf, seed)
        torch.manual_seed(seed + 1000)
        self.net = nn.ModuleDict(dict(G=self.net, T=Trans(H)))

    def scores(self, B, zkey_override=None):
        hh = self.net["G"](self.net["T"](B["b"], B["a"], B["d"]), B["f"])
        return self.policy(hh, B["z"]), hh


def batch_d(exs, mu, sd):
    B = batch(exs, "copy", "z_p", mu, sd)
    seg = B["seg"]
    B["a"] = torch.as_tensor(np.stack([e["a_row"] for e in exs]).astype(np.float32))[seg]
    B["d"] = torch.as_tensor(np.array([e["dir"] for e in exs], dtype=np.float32))[seg][:, None]
    return B


def fit_d(arm, train, mu, sd, hvar, epochs=8, bs=32, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(arm.net.parameters(), lr=1e-3)
    for ep in range(epochs):
        order = rng.permutation(len(train))
        for s in range(0, len(order), bs):
            B = batch_d([train[j] for j in order[s:s + bs]], mu, sd)
            loss = arm.lossf(B, hvar)
            opt.zero_grad(); loss.backward(); opt.step()
    return arm


def cmd_fit(a):
    from tools.real_child_check import load_model
    torch.set_num_threads(4)
    model = load_model(CKPT)
    for p in model.parameters():
        p.requires_grad_(False)
    policy = model.policy
    train = [e for s in FIT for e in load(s, policy)]
    allf = np.concatenate([e["feat"] for e in train])
    mu, sd = torch.as_tensor(allf.mean(0)), torch.as_tensor(allf.std(0) + 1e-6)
    hvar = torch.as_tensor(np.concatenate([e["h"] for e in train[::5]]).astype(np.float32).var(0) + 1e-6)
    H, nf = train[0]["h"].shape[1], allf.shape[1]
    heads = dict(mu=mu, sd=sd, H=H, nf=nf)
    for name, cfg in CFG.items():
        for s in range(NSEEDS):
            t = time.time()
            arm = fit(Arm(*cfg, policy, H, nf, s), train, mu, sd, hvar, 8, seed=s)
            heads[(name, s)] = arm.net.state_dict()
            print(name, s, f"{time.time()-t:.0f}s", flush=True)
    for s in range(NSEEDS):
        t = time.time()
        arm = fit_d(ArmD(policy, H, nf, s), train, mu, sd, hvar, 8, seed=s)
        heads[("D", s)] = arm.net.state_dict()
        print("D", s, f"{time.time()-t:.0f}s", flush=True)
    torch.save(heads, a.heads)


# ----------------------------------------------------------------------------
def _eval_instance(job):
    seed, heads_path = job
    from tools.real_child_check import load_model
    torch.set_num_threads(1)
    model = load_model(CKPT)
    policy, dyn = model.policy, model.dynamics
    hd = torch.load(heads_path, weights_only=False)
    mu, sd, H, nf = hd["mu"], hd["sd"], hd["H"], hd["nf"]
    nets = {}
    for s in range(NSEEDS):
        gB = G(H, nf); gB.load_state_dict(hd[("B", s)])
        gC = G(H, nf); gC.load_state_dict(hd[("C", s)])
        dA = Direct(2 * H + nf, 128); dA.load_state_dict(hd[("A", s)])
        dD = nn.ModuleDict(dict(G=G(H, nf), T=Trans(H))); dD.load_state_dict(hd[("D", s)])
        nets[s] = (gB, gC, dA, dD)

    z_ = np.load(DATA / f"medium_{seed}.npz"); d = {k: z_[k] for k in z_.files}; del z_
    N = len(d["node"]); idx = {int(n): i for i, n in enumerate(d["node"])}
    par = np.array([idx.get(int(p), -1) for p in d["parent"]])
    off, Fall = d["F_off"], d["F"]
    hT = torch.as_tensor(d["h"].astype(np.float32)) if False else None
    h16 = d["h"]
    zs = torch.as_tensor(d["z"])
    # real token history per node (anchor histories only; computed from encoded states)
    tok = [None] * N
    with torch.no_grad():
        for i in range(N):
            p = par[i]
            if p >= 0:
                a = torch.as_tensor(h16[p][int(d["var"][i])].astype(np.float32))[None]
                _, tok[i] = dyn.step(zs[p][None], a, tok[p], float(d["dir"][i]))
    sb = {}
    for line in open(PHASE_A):
        r = json.loads(line)
        if r["seed"] == seed:
            pc = []
            for x in r["rows"]:
                if "sb" in x:
                    sb[x["node"]] = x["sb"]
                    pc.append(1 - x["sb"].get(str(x["pc0"]), np.nan) / max(x["sb"].values()))
            pc0 = float(np.nanmean(pc)); fresh_reg = float(np.nanmean(
                [1 - x["sb"][str(x["fresh"])] / max(x["sb"].values()) for x in r["rows"] if "sb" in x]))

    def feat(j, U):
        p = par[j]
        Oc, Op = d["xv"][j][U][:, OCOLS], d["xv"][p][U][:, OCOLS]
        oc, op = d["obj"][j], d["obj"][p]
        dobj = (oc - op) / max(abs(op), 1.0) if np.isfinite(oc) and np.isfinite(op) else 0.0
        f = np.concatenate([Oc, Oc - Op, (U == d["var"][j]).astype(np.float32)[:, None],
                            np.full((len(U), 1), d["dir"][j]), np.full((len(U), 1), 100.0 * dobj)], 1)
        return (torch.as_tensor(f.astype(np.float32)) - mu) / sd

    acc = {}          # (spec, arm, seed) -> lists

    def add(spec, arm, s, v, F, u, hfresh, hh, node, choice):
        ch = int(F[int(np.argmax(v))])
        L = acc.setdefault((spec, arm, s), dict(top1=[], rho=[], lerr=[], hmse=[], reg=[]))
        L["top1"].append(ch == choice)
        ra, rb = np.argsort(np.argsort(v)), np.argsort(np.argsort(u))
        L["rho"].append(float(np.corrcoef(ra, rb)[0, 1]) if len(v) > 2 else np.nan)
        L["lerr"].append(float(np.mean(((v - v.mean()) - (u - u.mean())) ** 2)))
        if hh is not None:
            L["hmse"].append(float(((hh - hfresh) ** 2).mean()))
        if node in sb:
            s_ = sb[node]; best = max(s_.values()); x = s_.get(str(ch))
            L["reg"].append(np.nan if x is None or best <= 0 else 1 - x / best)

    timing = {}
    n_t = 0
    with torch.no_grad():
        for n in range(N):
            if d["depth"][n] < 7 or par[n] < 0:
                continue
            F = Fall[off[n]:off[n + 1]]
            Ft = torch.as_tensor(F)
            hfresh = torch.as_tensor(h16[n][F].astype(np.float32))
            u = policy(hfresh, zs[n][None].expand(len(F), -1)).numpy()
            choice = int(d["choice"][n]); node = int(d["node"][n])
            chain = [n]
            while par[chain[0]] >= 0 and len(chain) <= max(KS):
                chain.insert(0, par[chain[0]])
            # chain[-1] = n; ancestor at distance k = chain[-1-k]
            specs = [(str(k), len(chain) - 1 - k) for k in KS if len(chain) - 1 - k >= 0]
            a6 = n
            while d["depth"][a6] > 6:
                a6 = par[a6]
            specs.append(("a6", None))
            n_t += 1
            for spec, ai in specs:
                if spec == "a6":
                    path = [a6]; cur = n; tmp = []
                    while cur != a6:
                        tmp.insert(0, cur); cur = par[cur]
                    path = [a6] + tmp
                else:
                    path = chain[ai:]
                A = path[0]; steps = path[1:]
                acts = np.array([int(d["var"][j]) for j in steps], dtype=np.int64)
                U = np.unique(np.concatenate([F, acts]))
                pos = {int(v): i for i, v in enumerate(U)}
                fi = torch.as_tensor([pos[int(v)] for v in F])
                hA = torch.as_tensor(h16[A][U].astype(np.float32))
                zA = zs[A][None]
                zF = zA.expand(len(F), -1)
                feats = [feat(j, U) for j in steps]
                fn = feats[-1][fi]
                # references
                add(spec, "copy", 0, policy(hA[fi], zF).numpy(), F, u, hfresh, hA[fi], node, choice)
                hh, z, tk = hA.clone(), zA, tok[A]
                for j, st in enumerate(steps):
                    a = hh[pos[int(d["var"][st])]][None]
                    z, tk = dyn.step(z, a, tk, float(d["dir"][st]))
                    hh = dyn.var_dynamics(hh[None], z, a)[0]
                add(spec, "dyn", 0, policy(hh[fi], zF).numpy(), F, u, hfresh, hh[fi], node, choice)
                timed = spec == "8" and n_t <= 40
                for s, (gB, gC, dA, dD) in nets.items():
                    # A: fixed-anchor direct scorer
                    v = dA(torch.cat([hA[fi], zF, fn], -1)).squeeze(-1).numpy()
                    add(spec, "A", s, v, F, u, hfresh, None, node, choice)
                    # E: fixed anchor + G
                    he = gB(hA[fi], fn)
                    add(spec, "E", s, policy(he, zF).numpy(), F, u, hfresh, he, node, choice)
                    # B: recursive copy + G
                    t0 = time.perf_counter()
                    hb = hA.clone()
                    for j, st in enumerate(steps):
                        hb = gB(hb, feat(st, U) if timed else feats[j])
                    vb = policy(hb[fi], zF).numpy()
                    tb = time.perf_counter() - t0
                    add(spec, "B", s, vb, F, u, hfresh, hb[fi], node, choice)
                    # C: recursive pretrained dynamics + G
                    t0 = time.perf_counter()
                    hc, z, tk = hA.clone(), zA, tok[A]
                    for j, st in enumerate(steps):
                        a = hc[pos[int(d["var"][st])]][None]
                        z, tk = dyn.step(z, a, tk, float(d["dir"][st]))
                        hc = gC(dyn.var_dynamics(hc[None], z, a)[0], feat(st, U) if timed else feats[j])
                    vc = policy(hc[fi], zF).numpy()
                    tc = time.perf_counter() - t0
                    add(spec, "C", s, vc, F, u, hfresh, hc[fi], node, choice)
                    # D: from-scratch transition + G
                    t0 = time.perf_counter()
                    hdd = hA.clone()
                    for j, st in enumerate(steps):
                        a = hdd[pos[int(d["var"][st])]][None]
                        hdd = dD["G"](dD["T"](hdd, a, torch.tensor([[float(d["dir"][st])]])),
                                      feat(st, U) if timed else feats[j])
                    vd = policy(hdd[fi], zF).numpy()
                    td = time.perf_counter() - t0
                    add(spec, "D", s, vd, F, u, hfresh, hdd[fi], node, choice)
                    if timed and s == 0:
                        for k_, t_ in (("B", tb), ("C", tc), ("D", td)):
                            timing.setdefault(k_, []).append((t_, len(steps), len(U)))
    out = {}
    for (spec, arm, s), L in acc.items():
        out[f"{spec}|{arm}|{s}"] = dict(n=len(L["top1"]), nsb=int(np.sum(~np.isnan(L["reg"]))) if L["reg"] else 0,
                                        top1=float(np.mean(L["top1"])), rho=float(np.nanmean(L["rho"])),
                                        lerr=float(np.mean(L["lerr"])),
                                        hmse=float(np.mean(L["hmse"])) if L["hmse"] else None,
                                        reg=float(np.nanmean(L["reg"])) if L["reg"] else None)
    tm = {k: dict(ms_per_step=1000 * float(np.mean([t / st for t, st, _ in v])),
                  rows=float(np.mean([r for _, _, r in v]))) for k, v in timing.items()}
    return dict(seed=seed, pc0=pc0, fresh=fresh_reg, metrics=out, timing=tm, targets=n_t)


def cmd_eval(a):
    jobs = [(s, a.heads) for s in DEV]
    res = []
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_eval_instance, jobs):
            res.append(r); print(r["seed"], r["targets"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--heads", required=True)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cmd_fit(a) if a.cmd == "fit" else cmd_eval(a)


if __name__ == "__main__":
    main()
