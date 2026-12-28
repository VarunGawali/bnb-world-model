"""
CPU test 4, step 1 — fit and evaluate one-step correction heads
(results/latent_corr/preregistration.md). Encoder, dynamics and policy frozen.

python tools/latent_corr_fit.py --out results/latent_corr/step1.json
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

CKPT = "checkpoints/v3/joint/phase4_best.pt"
DATA = Path("checkpoints/latent_corr")
OCOLS = [3, 4, 5, 6, 13, 14, 16, 17, 18]    # dynamic variable inputs of the encoder
FIT = list(range(1300, 1309)); VAL = [1309, 1310, 1311]; DEV = list(range(750051, 750061))
PHASE_A = "results/latent_prop/offline_medium.jsonl"


def load(seed, policy, min_depth=1, keep_h=True):
    z = np.load(DATA / f"medium_{seed}.npz")
    d = {k: z[k] for k in z.files}          # read every array once
    del z
    idx = {int(n): i for i, n in enumerate(d["node"])}
    off, Fall = d["F_off"], d["F"]
    ex = []
    for i in range(len(d["node"])):
        if not d["has_parent"][i] or d["depth"][i] < min_depth:
            continue
        p = idx[int(d["parent"][i])]
        F = Fall[off[i]:off[i + 1]]
        hn = torch.as_tensor(d["h"][i][F].astype(np.float32))
        zn = torch.as_tensor(d["z"][i])[None]
        with torch.no_grad():
            u = policy(hn, zn.expand(len(F), -1))
        Oc, Op = d["xv"][i][F][:, OCOLS], d["xv"][p][F][:, OCOLS]
        obj_p, obj_c = d["obj"][p], d["obj"][i]
        dobj = (obj_c - obj_p) / max(abs(obj_p), 1.0) if np.isfinite(obj_c) and np.isfinite(obj_p) else 0.0
        act = (F == d["var"][i]).astype(np.float32)
        feat = np.concatenate([Oc, Oc - Op, act[:, None], np.full((len(F), 1), d["dir"][i]),
                               np.full((len(F), 1), 100.0 * dobj)], axis=1).astype(np.float32)
        ex.append(dict(node=int(d["node"][i]), depth=int(d["depth"][i]), F=F, choice=int(d["choice"][i]),
                       b_copy=d["h"][p][F], b_dyn=d["dyn_rows"][off[i]:off[i + 1]],
                       a_row=d["h"][p][int(d["var"][i])], dir=float(d["dir"][i]),
                       h=d["h"][i][F] if keep_h else None, u=u.numpy(), feat=feat,
                       z_p=d["z"][p], z_n=d["z"][i], z_dyn=d["dyn_z"][i]))
    return ex


class G(nn.Module):
    def __init__(self, H, nf, hid=128):
        super().__init__()
        self.l1 = nn.Linear(H + nf, hid); self.l2 = nn.Linear(hid, H)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, b, f):
        return b + self.l2(Fn.gelu(self.l1(torch.cat([b, f], -1))))


class Direct(nn.Module):
    def __init__(self, nin, hid):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nin, hid), nn.GELU(), nn.Linear(hid, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def batch(exs, prior, zkey, mu, sd):
    seg = np.concatenate([np.full(len(e["F"]), j) for j, e in enumerate(exs)])
    cat = lambda k: torch.as_tensor(np.concatenate([e[k] for e in exs]).astype(np.float32))
    f = (cat("feat") - mu) / sd
    z = torch.as_tensor(np.stack([e[zkey] for e in exs]))[torch.as_tensor(seg)]
    b = cat("b_copy" if prior == "copy" else "b_dyn") if prior else None
    return dict(seg=torch.as_tensor(seg), n=len(exs), f=f, z=z, b=b, h=cat("h") if exs[0]["h"] is not None else None, u=cat("u"),
                hp=cat("b_copy"))


def seg_logsoftmax(x, seg, n):
    mx = torch.full((n,), -1e30).scatter_reduce(0, seg, x.detach(), "amax")
    e = torch.exp(x - mx[seg])
    s = torch.zeros(n).index_add(0, seg, e)
    return x - mx[seg] - torch.log(s[seg])


class Arm:
    def __init__(self, kind, prior, loss, T, lam, policy, H, nf, seed):
        torch.manual_seed(seed)
        self.kind, self.prior, self.loss, self.T, self.lam, self.policy = kind, prior, loss, T, lam, policy
        if kind == "G":
            self.net = G(H, nf)
        elif kind == "lp":
            self.net = Direct(nf, 128 + 64)
        else:  # cached + LP direct, parameter-matched to G
            self.net = Direct(2 * H + nf, 128)

    def scores(self, B, zkey_override=None):
        if self.kind == "G":
            hh = self.net(B["b"], B["f"])
            return self.policy(hh, B["z"]), hh
        if self.kind == "lp":
            return self.net(B["f"]), None
        return self.net(torch.cat([B["hp"], B["z"], B["f"]], -1)), None

    def lossf(self, B, hvar):
        v, hh = self.scores(B)
        L = 0.0
        if self.kind == "G" and self.loss in ("rec", "kl"):
            L = L + (((hh - B["h"]) ** 2) / hvar).mean() * (1.0 if self.loss == "rec" else self.lam)
        if self.loss == "kl":
            lp_t = seg_logsoftmax(B["u"] / self.T, B["seg"], B["n"])
            lq = seg_logsoftmax(v / self.T, B["seg"], B["n"])
            kl = torch.zeros(B["n"]).index_add(0, B["seg"], lp_t.exp() * (lp_t - lq))
            L = L + self.T ** 2 * kl.mean()
        return L


def fit(arm, train, mu, sd, hvar, epochs=8, bs=32, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(arm.net.parameters(), lr=1e-3)
    zkey = "z_p"
    for ep in range(epochs):
        order = rng.permutation(len(train))
        for s in range(0, len(order), bs):
            B = batch([train[j] for j in order[s:s + bs]], arm.prior, zkey, mu, sd)
            loss = arm.lossf(B, hvar)
            opt.zero_grad(); loss.backward(); opt.step()
    return arm


def predict(arm, exs, mu, sd, zkey="z_p"):
    out = []
    with torch.no_grad():
        for s in range(0, len(exs), 64):
            chunk = exs[s:s + 64]
            B = batch(chunk, arm.prior, zkey, mu, sd)
            v = (arm.scores(B)[0] if arm.kind == "G" else arm.scores(B)[0]).numpy()
            seg = B["seg"].numpy()
            for j, e in enumerate(chunk):
                out.append(v[seg == j])
    return out


def metrics(exs, scores, sbmap):
    agree, lerr, regs = [], [], []
    for e, v in zip(exs, scores):
        if e["depth"] < 7:
            continue
        ch = int(e["F"][int(np.argmax(v))])
        agree.append(ch == e["choice"])
        u = e["u"]; lerr.append(float(np.mean(((v - v.mean()) - (u - u.mean())) ** 2)))
        sb = sbmap.get(e["node"])
        if sb is not None:
            best = max(sb.values()); x = sb.get(str(ch))
            regs.append(np.nan if x is None or best <= 0 else 1 - x / best)
    return float(np.mean(agree)), float(np.mean(lerr)), float(np.nanmean(regs)) if regs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    from tools.real_child_check import load_model
    torch.set_num_threads(4)
    model = load_model(CKPT)
    for p in model.parameters():
        p.requires_grad_(False)
    policy = model.policy
    t0 = time.time()
    train = [e for s in FIT for e in load(s, policy)]
    val = [e for s in VAL for e in load(s, policy, keep_h=False)]
    dev = {s: load(s, policy, min_depth=7, keep_h=False) for s in DEV}
    print(f"loaded fit {len(train)} val {len(val)} dev {sum(map(len, dev.values()))} nodes ({time.time()-t0:.0f}s)", flush=True)
    allf = np.concatenate([e["feat"] for e in train])
    mu, sd = torch.as_tensor(allf.mean(0)), torch.as_tensor(allf.std(0) + 1e-6)
    hvar = torch.as_tensor(np.concatenate([e["h"] for e in train[::5]]).astype(np.float32).var(0) + 1e-6)
    H, nf = train[0]["h"].shape[1], allf.shape[1]

    # Phase A SB probes, joined by node id after checking choice and candidate set
    sbmaps, joined = {}, {}
    for line in open(PHASE_A):
        r = json.loads(line)
        if r["seed"] not in dev:
            continue
        ch = {e["node"]: e for e in dev[r["seed"]]}
        m, ok, bad = {}, 0, 0
        for x in r["rows"]:
            e = ch.get(x["node"])
            if e is None or e["choice"] != x["fresh"]:
                bad += 1; continue
            if "sb" in x:
                if set(map(int, x["sb"])) <= set(e["F"].tolist()):
                    m[x["node"]] = x["sb"]; ok += 1
                else:
                    bad += 1
        sbmaps[r["seed"]] = m; joined[r["seed"]] = (ok, bad)
    print("SB join (ok, mismatched):", joined, flush=True)

    # references on dev
    def ref_scores(exs, kind):
        out = []
        with torch.no_grad():
            for e in exs:
                if kind == "fresh":
                    out.append(e["u"]); continue
                b = torch.as_tensor((e["b_copy"] if kind == "copy" else e["b_dyn"]).astype(np.float32))
                z = torch.as_tensor(e["z_p"] if kind == "copy" else e["z_dyn"])[None].expand(len(e["F"]), -1)
                out.append(policy(b, z).numpy())
        return out

    res = {"refs": {}, "arms": {}, "joined": joined}
    pc = {}
    for line in open(PHASE_A):
        r = json.loads(line)
        if r["seed"] in dev:
            sb = sbmaps[r["seed"]]
            pc[r["seed"]] = float(np.nanmean([1 - x["sb"].get(str(x["pc0"]), np.nan) / max(x["sb"].values())
                                              for x in r["rows"] if x["node"] in sb]))
    res["refs"]["pc0"] = {"reg": pc}
    for kind in ("fresh", "copy", "dyn"):
        res["refs"][kind] = {s: metrics(dev[s], ref_scores(dev[s], kind), sbmaps[s]) for s in DEV}
        print(kind, np.round(np.mean([v for v in res["refs"][kind].values()], axis=0), 3), flush=True)

    configs = []
    for prior in ("copy", "dyn"):
        configs.append(("G", prior, "rec", 1.0, 1.0))
        for T in (1.0, 2.0):
            for lam in (0.1, 1.0):
                configs.append(("G", prior, "kl", T, lam))
    for T in (1.0, 2.0):
        configs.append(("lp", None, "kl", T, 0.0))
        configs.append(("direct", None, "kl", T, 0.0))

    def val_agree(arm):
        return metrics(val, predict(arm, val, mu, sd), {})[0]

    # select T/lambda per (kind, prior, loss) on validation with seed 0
    chosen = {}
    for cfg in configs:
        t = time.time()
        arm = fit(Arm(*cfg, policy, H, nf, 0), train, mu, sd, hvar, a.epochs, seed=0)
        va = val_agree(arm)
        key = cfg[:3]
        print(f"  {cfg} val agree {va:.3f} ({time.time()-t:.0f}s)", flush=True)
        if key not in chosen or va > chosen[key][1]:
            chosen[key] = (cfg, va, arm)
    for key, (cfg, va, arm0) in chosen.items():
        name = f"{cfg[0]}-{cfg[1]}-{cfg[2]}" if cfg[1] else f"{cfg[0]}-{cfg[2]}"
        per_seed = []
        for sd_i in range(a.seeds):
            arm = arm0 if sd_i == 0 else fit(Arm(*cfg, policy, H, nf, sd_i), train, mu, sd, hvar, a.epochs, seed=sd_i)
            m = {s: metrics(dev[s], predict(arm, dev[s], mu, sd), sbmaps[s]) for s in DEV}
            diag = None
            if cfg[0] == "G":
                diag = {s: metrics(dev[s], predict(arm, dev[s], mu, sd, zkey="z_dyn"), sbmaps[s]) for s in DEV}
            per_seed.append(dict(dev=m, dev_zpred=diag))
            if sd_i == 0:
                # head time, single thread, one node
                torch.set_num_threads(1)
                e = dev[DEV[0]][500]
                B = batch([e], arm.prior, "z_p", mu, sd)
                with torch.no_grad():
                    tt = time.perf_counter()
                    for _ in range(50):
                        arm.scores(B)
                    ht = (time.perf_counter() - tt) / 50
                torch.set_num_threads(4)
        res["arms"][name] = dict(cfg=list(cfg), val_agree=va, head_ms=1000 * ht, seeds=per_seed)
        mm = np.mean([[np.mean([ps["dev"][s][i] for s in DEV]) for i in range(3)] for ps in per_seed], axis=0)
        print(f"{name}: T={cfg[3]} lam={cfg[4]} dev agree {mm[0]:.3f} lerr {mm[1]:.3f} reg {mm[2]:.3f} head {1000*ht:.2f} ms", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), default=lambda o: o if not isinstance(o, np.generic) else o.item())


if __name__ == "__main__":
    main()
