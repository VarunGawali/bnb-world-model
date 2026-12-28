"""
CPU test 4 step 2, Stage B — unrolled multi-step training of correction arms
(results/latent_corr/multistep_preregistration.md, refinements of 2026-12-29).
Encoder, pretrained dynamics and v3 policy frozen.

Fix vs Stage A: every row a rollout touches (candidates of every path node and
branched variables, fractional or not) is in training, and feature
standardisation is computed over those rows (Stage A's heads only ever saw
fractional rows, where 9 of 21 inputs are constant → ±1e6 after
standardisation on integral rows).

Arms (all recursive arms end each step with a learnable LayerNorm; same G):
  A  fixed-anchor direct scorer  MLP(h_A, z_A, obs_j)
  E  fixed anchor + G            LN(h_A + G(h_A, obs_j))
  B  recursive copy + G          h_j = LN(h + G(h, obs_j))
  C  pretrained dynamics + G     p = Fdyn(h, a_j, z-chain); h_j = LN(p + G(p, obs_j))
  R  frozen RANDOM-init dynamics (same architecture) + G   (pretraining control)
  D  trainable new transition + G
Loss per visited step j: T^2 KL(fresh_j || pred_j) over node j's candidates
(primary) + lam_h * normalised MSE to fresh rows (auxiliary; not for A).
Curriculum: horizons 1, 2, 4, 8 (epochs 1, 1, 1, 2); identical for all arms.
lam_h in {0.1, 1} chosen on validation (seed 0), then seeds 1, 2.

  python tools/latent_corr_stageB.py build
  python tools/latent_corr_stageB.py train
  python tools/latent_corr_stageB.py eval --out results/latent_corr/stageB_dev.json
"""
import argparse, copy, json, pickle, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from tools.latent_corr_fit import CKPT, DATA, OCOLS, FIT, VAL, DEV, PHASE_A

KMAX = 8
ARMS = ["A", "E", "B", "C", "R", "D"]
LAMS = [0.1, 1.0]
NSEEDS = 3
T = 1.0
CURRIC = [(1, 1), (2, 1), (4, 1), (8, 2)]
HEADS = Path("checkpoints/latent_corr/stageB_heads")
SAMPLES = {"fit": 180, "val": 120}
EVAL_KS = (1, 2, 4, 8, 16)


def load_model_frozen():
    from tools.real_child_check import load_model
    m = load_model(CKPT)
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def random_dynamics(dyn, seed=777):
    r = copy.deepcopy(dyn)
    torch.manual_seed(seed)
    for mod in r.modules():
        if hasattr(mod, "reset_parameters") and mod is not r:
            mod.reset_parameters()
    for p in r.parameters():
        p.requires_grad_(False)
    r.eval()
    return r


def inst(seed):
    z = np.load(DATA / f"medium_{seed}.npz"); d = {k: z[k] for k in z.files}; del z
    idx = {int(n): i for i, n in enumerate(d["node"])}
    d["par"] = np.array([idx.get(int(p), -1) for p in d["parent"]])
    return d


def raw_feat(d, j, U):
    p = d["par"][j]
    Oc, Op = d["xv"][j][U][:, OCOLS], d["xv"][p][U][:, OCOLS]
    oc, op = d["obj"][j], d["obj"][p]
    dobj = (oc - op) / max(abs(op), 1.0) if np.isfinite(oc) and np.isfinite(op) else 0.0
    return np.concatenate([Oc, Oc - Op, (U == d["var"][j]).astype(np.float32)[:, None],
                           np.full((len(U), 1), d["dir"][j]), np.full((len(U), 1), 100.0 * dobj)],
                          1).astype(np.float32)


def history(d, A):
    """Edges root -> A as (z_parent, a_row, dir) for building token histories."""
    chain = [A]
    while d["par"][chain[0]] >= 0:
        chain.insert(0, d["par"][chain[0]])
    out = []
    for c in chain[1:]:
        p = d["par"][c]
        out.append((d["z"][p], d["h"][p][int(d["var"][c])].astype(np.float32), float(d["dir"][c])))
    return out


def tokens(dyn, hist):
    tok = None
    with torch.no_grad():
        for zp, a, dr in hist:
            _, tok = dyn.step(torch.as_tensor(zp)[None], torch.as_tensor(a)[None], tok, dr)
    return tok


def cands(d, j):
    return d["F"][d["F_off"][j]:d["F_off"][j + 1]]


# ----------------------------------------------------------------------------- build
def cmd_build(a):
    model = load_model_frozen()
    rng = np.random.default_rng(0)
    for split, seeds in (("fit", FIT), ("val", VAL)):
        out = []
        for s in seeds:
            d = inst(s)
            N = len(d["node"])
            ok = []
            for n in range(N):
                c, k = n, 0
                while k < KMAX and d["par"][c] >= 0:
                    c = d["par"][c]; k += 1
                if k == KMAX:
                    ok.append(n)
            for n in rng.choice(ok, size=min(SAMPLES[split], len(ok)), replace=False):
                path = [n]
                for _ in range(KMAX):
                    path.insert(0, d["par"][path[0]])
                A, steps = path[0], path[1:]
                acts = np.array([int(d["var"][j]) for j in steps])
                U = np.unique(np.concatenate([cands(d, j) for j in steps] + [acts]))
                pos = {int(v): i for i, v in enumerate(U)}
                cand_idx, teach = [], []
                for j in steps:
                    F = cands(d, j)
                    ci = np.array([pos[int(v)] for v in F])
                    with torch.no_grad():
                        u = model.policy(torch.as_tensor(d["h"][j][F].astype(np.float32)),
                                         torch.as_tensor(d["z"][j])[None].expand(len(F), -1)).numpy()
                    cand_idx.append(ci); teach.append(u.astype(np.float32))
                out.append(dict(seed=s, U=U, hA=d["h"][A][U], zA=d["z"][A], hist=history(d, A),
                                hf=np.stack([d["h"][j][U] for j in steps]),
                                feat=np.stack([raw_feat(d, j, U) for j in steps]),
                                cand=cand_idx, teach=teach,
                                act=np.array([pos[int(v)] for v in acts]),
                                dirs=np.array([float(d["dir"][j]) for j in steps], dtype=np.float32)))
            print(split, s, len(out), flush=True)
            del d
        HEADS.mkdir(parents=True, exist_ok=True)
        pickle.dump(out, open(HEADS / f"samples_{split}.pkl", "wb"))
    fit = pickle.load(open(HEADS / "samples_fit.pkl", "rb"))
    allf = np.concatenate([x["feat"].reshape(-1, x["feat"].shape[-1]) for x in fit])
    hall = np.concatenate([x["hf"].reshape(-1, x["hf"].shape[-1]).astype(np.float32) for x in fit[::4]])
    stats = dict(mu=allf.mean(0), sd=np.maximum(allf.std(0), 1e-2), hvar=hall.var(0) + 1e-6,
                 row_std=float(hall.std(1).mean()), row_mean=hall.mean(0))
    pickle.dump(stats, open(HEADS / "stats.pkl", "wb"))
    print("feature sd", np.round(stats["sd"], 3).tolist(), flush=True)


# ----------------------------------------------------------------------------- arms
class Gnet(nn.Module):
    def __init__(self, H, nf, hid=128):
        super().__init__()
        self.l1 = nn.Linear(H + nf, hid); self.l2 = nn.Linear(hid, H)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, b, f):
        return self.l2(Fn.gelu(self.l1(torch.cat([b, f], -1))))


class Trans(nn.Module):
    def __init__(self, H, hid=128):
        super().__init__()
        self.l1 = nn.Linear(2 * H + 1, hid); self.l2 = nn.Linear(hid, H)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, h, a, d):
        x = torch.cat([h, a.expand_as(h), torch.full((h.size(0), 1), float(d))], -1)
        return h + self.l2(Fn.gelu(self.l1(x)))


class ArmNet(nn.Module):
    def __init__(self, kind, H, nf, stats, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.kind = kind
        if kind == "A":
            self.direct = nn.Sequential(nn.Linear(2 * H + nf, 128), nn.GELU(), nn.Linear(128, 1))
        else:
            self.G = Gnet(H, nf)
            self.ln = nn.LayerNorm(H)
            with torch.no_grad():
                self.ln.weight.fill_(stats["row_std"]); self.ln.bias.copy_(torch.as_tensor(stats["row_mean"]))
        if kind == "D":
            self.T = Trans(H)

    def rollout(self, hA, zA, tok, feats, act, dirs, dyn, policy, cand):
        """Returns per-step candidate scores, per-step states (None for A), last residual norm."""
        scores, states, res = [], [], None
        h, z, tk = hA, zA, tok
        for j in range(len(feats)):
            f = feats[j]
            if self.kind == "A":
                ci = cand[j]
                scores.append(self.direct(torch.cat([hA[ci], zA.expand(len(ci), -1), f[ci]], -1)).squeeze(-1))
                states.append(None); continue
            if self.kind == "E":
                prior = hA
            elif self.kind == "B":
                prior = h
            elif self.kind in ("C", "R"):
                a = h[act[j]][None]
                z, tk = dyn.step(z, a, tk, float(dirs[j]))
                prior = dyn.var_dynamics(h[None], z, a)[0]
            else:  # D
                prior = self.T(h, h[act[j]][None], dirs[j])
            r = self.G(prior, f)
            h = self.ln(prior + r)
            res = r
            states.append(h)
            scores.append(policy(h[cand[j]], zA.expand(len(cand[j]), -1)))
        return scores, states, (None if res is None else float(res.detach().norm(dim=-1).mean()))


def seg_kl(u, v):
    lp = Fn.log_softmax(u / T, -1); lq = Fn.log_softmax(v / T, -1)
    return T * T * (lp.exp() * (lp - lq)).sum()


# ----------------------------------------------------------------------------- train
def _train(job):
    kind, seed, lam = job
    torch.set_num_threads(1)
    model = load_model_frozen()
    dyn = {"C": model.dynamics, "R": random_dynamics(model.dynamics)}.get(kind)
    stats = pickle.load(open(HEADS / "stats.pkl", "rb"))
    mu, sd = torch.as_tensor(stats["mu"]), torch.as_tensor(stats["sd"])
    hvar = torch.as_tensor(stats["hvar"])
    fit = pickle.load(open(HEADS / "samples_fit.pkl", "rb"))
    val = pickle.load(open(HEADS / "samples_val.pkl", "rb"))
    H, nf = fit[0]["hA"].shape[1], fit[0]["feat"].shape[-1]
    net = ArmNet(kind, H, nf, stats, seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    def prep(x):
        tok = tokens(dyn, x["hist"]) if dyn is not None else None
        return (torch.as_tensor(x["hA"].astype(np.float32)), torch.as_tensor(x["zA"])[None], tok,
                [(torch.as_tensor(f) - mu) / sd for f in x["feat"]], x["act"], x["dirs"],
                [torch.as_tensor(c) for c in x["cand"]])

    t0 = time.time()
    for hor, epochs in CURRIC:
        for ep in range(epochs):
            order = rng.permutation(len(fit))
            for bi, i in enumerate(order):
                x = fit[i]
                hA, zA, tok, feats, act, dirs, cand = prep(x)
                sc, st, _ = net.rollout(hA, zA, tok, feats[:hor], act, dirs, dyn, model.policy, cand)
                L = 0.0
                for j in range(hor):
                    L = L + seg_kl(torch.as_tensor(x["teach"][j]), sc[j])
                    if st[j] is not None:
                        L = L + lam * (((st[j] - torch.as_tensor(x["hf"][j].astype(np.float32))) ** 2) / hvar).mean()
                (L / hor / 8).backward()
                if bi % 8 == 7:
                    opt.step(); opt.zero_grad()
            opt.step(); opt.zero_grad()
    # validation: top-1 agreement at steps 4 and 8
    agree = {4: [], 8: []}
    with torch.no_grad():
        for x in val:
            hA, zA, tok, feats, act, dirs, cand = prep(x)
            sc, _, _ = net.rollout(hA, zA, tok, feats, act, dirs, dyn, model.policy, cand)
            for k in (4, 8):
                agree[k].append(int(np.argmax(sc[k - 1].numpy()) == np.argmax(x["teach"][k - 1])))
    va = float(np.mean(agree[4] + agree[8]))
    torch.save(net.state_dict(), HEADS / f"{kind}_{seed}_{lam}.pt")
    return dict(kind=kind, seed=seed, lam=lam, val=va, val4=float(np.mean(agree[4])),
                val8=float(np.mean(agree[8])), minutes=(time.time() - t0) / 60)


def cmd_train(a):
    log = HEADS / "train_log.jsonl"
    done = {}
    if log.exists():
        for l in open(log):
            r = json.loads(l); done[(r["kind"], r["seed"], r["lam"])] = r

    def run(jobs):
        jobs = [j for j in jobs if j not in done]
        with Pool(a.workers, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(_train, jobs):
                done[(r["kind"], r["seed"], r["lam"])] = r
                with open(log, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(r, flush=True)
    run([(k, 0, l) for k in ARMS for l in LAMS])
    chosen = {k: max(LAMS, key=lambda l: done[(k, 0, l)]["val"]) for k in ARMS}
    print("chosen lam_h:", chosen, flush=True)
    json.dump(chosen, open(HEADS / "chosen.json", "w"))
    run([(k, s, chosen[k]) for k in ARMS for s in range(1, NSEEDS)])


# ----------------------------------------------------------------------------- eval
def _eval(seed):
    torch.set_num_threads(1)
    model = load_model_frozen()
    policy = model.policy
    dyns = {"C": model.dynamics, "R": random_dynamics(model.dynamics)}
    stats = pickle.load(open(HEADS / "stats.pkl", "rb"))
    mu, sd = torch.as_tensor(stats["mu"]), torch.as_tensor(stats["sd"])
    chosen = json.load(open(HEADS / "chosen.json"))
    d = inst(seed)
    H, nf = d["h"].shape[2], len(stats["mu"])
    nets = {}
    for k in ARMS:
        for s in range(NSEEDS):
            n_ = ArmNet(k, H, nf, stats, s); n_.load_state_dict(torch.load(HEADS / f"{k}_{s}_{chosen[k]}.pt"))
            n_.eval(); nets[(k, s)] = n_
    sb, pcs, frs = {}, [], []
    for line in open(PHASE_A):
        r = json.loads(line)
        if r["seed"] == seed:
            for x in r["rows"]:
                if "sb" in x:
                    sb[x["node"]] = x["sb"]; b = max(x["sb"].values())
                    pcs.append(1 - x["sb"].get(str(x["pc0"]), np.nan) / b)
                    frs.append(1 - x["sb"][str(x["fresh"])] / b)
    par, N = d["par"], len(d["node"])
    tokc = {}

    def tok_for(kind, A):
        if (kind, A) not in tokc:
            tokc[(kind, A)] = tokens(dyns[kind], history(d, A))
        return tokc[(kind, A)]

    acc = {}
    with torch.no_grad():
        for n in range(N):
            if d["depth"][n] < 7 or par[n] < 0:
                continue
            F = cands(d, n)
            hfresh = torch.as_tensor(d["h"][n][F].astype(np.float32))
            u = policy(hfresh, torch.as_tensor(d["z"][n])[None].expand(len(F), -1)).numpy()
            choice, node = int(d["choice"][n]), int(d["node"][n])
            chain = [n]
            while par[chain[0]] >= 0 and len(chain) <= max(EVAL_KS):
                chain.insert(0, par[chain[0]])
            specs = [(str(k), chain[len(chain) - 1 - k:]) for k in EVAL_KS if len(chain) - 1 - k >= 0]
            a6 = [n]
            while d["depth"][a6[0]] > 6:
                a6.insert(0, par[a6[0]])
            specs.append(("a6", a6))
            for spec, path in specs:
                A, steps = path[0], path[1:]
                acts = np.array([int(d["var"][j]) for j in steps])
                U = np.unique(np.concatenate([F, acts]))
                pos = {int(v): i for i, v in enumerate(U)}
                fi = torch.as_tensor([pos[int(v)] for v in F])
                act = np.array([pos[int(v)] for v in acts])
                dirs = np.array([float(d["dir"][j]) for j in steps], dtype=np.float32)
                feats = [(torch.as_tensor(raw_feat(d, j, U)) - mu) / sd for j in steps]
                # only the target's candidates are scored; intermediate scores unused
                cand = [fi] * len(steps)
                hA = torch.as_tensor(d["h"][A][U].astype(np.float32)); zA = torch.as_tensor(d["z"][A])[None]
                for (k, s), net in nets.items():
                    dyn = dyns.get(k)
                    tok = tok_for(k, A) if dyn is not None else None
                    t0 = time.perf_counter()
                    sc, st, rn = net.rollout(hA, zA, tok, feats, act, dirs, dyn, policy, cand)
                    dt = time.perf_counter() - t0
                    v = sc[-1].numpy()
                    ch = int(F[int(np.argmax(v))])
                    L = acc.setdefault(f"{spec}|{k}|{s}", dict(top1=[], rho=[], lerr=[], hmse=[], hnorm=[],
                                                               res=[], lmax=[], reg=[], ms=[]))
                    L["top1"].append(ch == choice)
                    ra, rb = np.argsort(np.argsort(v)), np.argsort(np.argsort(u))
                    L["rho"].append(float(np.corrcoef(ra, rb)[0, 1]) if len(v) > 2 else np.nan)
                    L["lerr"].append(float(np.mean(((v - v.mean()) - (u - u.mean())) ** 2)))
                    L["lmax"].append(float(np.abs(v).max()))
                    if st[-1] is not None:
                        L["hmse"].append(float(((st[-1][fi] - hfresh) ** 2).mean()))
                        L["hnorm"].append(float(st[-1][fi].norm(dim=-1).mean()))
                        L["res"].append(rn)
                    L["ms"].append(1000 * dt / len(steps))
                    if node in sb:
                        b = max(sb[node].values()); x = sb[node].get(str(ch))
                        L["reg"].append(np.nan if x is None or b <= 0 else 1 - x / b)
    out = {key: {m: (float(np.nanmean(v)) if len(v) else None) for m, v in L.items()} | {"n": len(L["top1"])}
           for key, L in acc.items()}
    return dict(seed=seed, pc0=float(np.nanmean(pcs)), fresh=float(np.nanmean(frs)), metrics=out)


def cmd_eval(a):
    res = []
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_eval, DEV):
            res.append(r); print(r["seed"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "eval"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
