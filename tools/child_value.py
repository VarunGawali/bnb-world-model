"""
Counterfactual diving with a learned child-value model: does the dynamics
model carry the information that makes exact lookahead work?

The ceiling test (tools/ceiling_test.py) showed that choosing, among the head's
top-4 candidates, the child with the lowest exact completion cost improves
whole dives substantially, while the child's LP bound does not. Here we learn
that completion value from different views of each candidate child and test
how much of the oracle's gain each view recovers:

  parent   the candidate as seen from the parent (fresh parent encoding):
           [h_j, z, h_j*z]                         -- no lookahead
  real     the real child: fresh encoding of the child state (needs a child
           LP solve + an encoder call):  [h_j, z, z_child, z_child - z]
  imag     the imagined child from the dynamics model (one batched step from
           the parent encoding, no LP, no encoder): [h_j, z, z_im, z_im - z]
  ctrl     capacity control for imag: [h_j, z, z, 0]  (same width, no child info)

Each view is scored by the same small MLP, trained with the cost-weighted
pairwise ranking loss within each state (as train_cc).

collect   python tools/child_value.py collect --tier medium --seeds 1300 --n 60 --out checkpoints/child_medium.npz
train     python tools/child_value.py train --data checkpoints/child_medium.npz --outdir results/child_value/medium
dive      python tools/child_value.py dive --tier medium --seeds 0 2 3 --n 5 --models results/child_value/medium --out ...
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.imagined_dive import CKPT, FRAC, Head, _continue, _repair, _solver

HEAD_CC = "results/imagined_dive/head_cc.pt"
DYN_CKPT = "checkpoints/v3dive2/phase3_best.pt"
VIEWS = ["parent", "real", "imag", "ctrl"]
K = 4


def _load(ckpt_dyn):
    from tools.real_child_check import load_model
    m = load_model(CKPT)
    d = load_model(ckpt_dyn) if ckpt_dyn else m
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    return m, d, head


@torch.no_grad()
def _views(s, dyn, A, lo, hi, basis, r, short, hp, zp, need_real=True):
    """Feature tensors [k, D] per view for the shortlisted candidates."""
    t = torch.as_tensor(short)
    hj = hp[t]
    zb = zp.expand(len(short), -1)
    out = {"parent": torch.cat([hj, zb, hj * zb], -1),
           "ctrl": torch.cat([hj, zb, zb, torch.zeros_like(zb)], -1)}
    # imagined children: one batched dynamics step per candidate
    B = len(short)
    zim, _, _ = dyn.dynamics_step_full_batched(zp.expand(B, -1), hj, hp.unsqueeze(0).expand(B, -1, -1), None, 1.0)
    out["imag"] = torch.cat([hj, zb, zim, zim - zb], -1)
    if need_real:
        zc = []
        for j in short:
            lj = lo.copy(); lj[j] = 1.0
            rc = s._lp_solve(lj, hi, basis)
            if rc.feasible:
                _, z1 = s._encode(rc.sol, lj, hi)
            else:
                z1 = zp
            zc.append(z1.reshape(1, -1))
        zc = torch.cat(zc, 0)
        out["real"] = torch.cat([hj, zb, zc, zc - zb], -1)
    return out


def _collect_job(job):
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, dyn_ckpt = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    m, dyn, head = _load(dyn_ckpt)
    s = _solver(m, A, b, c)
    rng = np.random.default_rng(seed * 7907 + idx)
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, rows = None, []
    with torch.no_grad():
        for _ in range(400):
            r = s._lp_solve(lo, hi, basis)
            if not r.feasible:
                break
            basis = r.basis
            if ((A @ lo) >= 1).all():
                break
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0:
                break
            hp, zp = s._encode(r.sol, lo, hi)
            sc = head(hp[torch.as_tensor(cand)], zp).numpy()
            order = cand[np.argsort(-sc, kind="stable")]
            short = order[:K]
            if len(short) >= 2:
                F = np.array([_continue(A, c, s, np.where(np.arange(n) == j, 1.0, lo), basis) for j in short])
                if np.ptp(F) > 1e-9:
                    v = _views(s, dyn, A, lo, hi, basis, r, short, hp, zp)
                    rows.append({**{k: t.half().numpy() for k, t in v.items()}, "F": F,
                                 "inst": f"{tier}_{seed}_{idx}"})
            # roll-in: head choice 60%, else uniform among the shortlist
            j = int(order[0]) if rng.random() < 0.6 else int(rng.choice(short))
            lo[j] = 1.0
    return rows


def collect(a):
    jobs = [(a.tier, s, i, a.dyn) for s in a.seeds for i in range(a.n)]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rows in enumerate(ex.map(_collect_job, jobs), 1):
            out.extend(rows)
            print(f"[{i}/{len(jobs)} {time.time()-t0:5.0f}s] {len(out)} states", flush=True)
    np.savez(a.out, **{k: np.array([r[k] for r in out], dtype=object) for k in VIEWS + ["F"]},
             inst=np.array([r["inst"] for r in out]))
    print(f"{len(out)} states -> {a.out}")


class V(torch.nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _fit(X, F, tr, va, seed, epochs=40):
    torch.manual_seed(seed)
    m = V(X[0].shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    T = lambda a: torch.tensor(np.asarray(a, np.float32))

    def loss(i):
        f = T(F[i]); sc = m(T(X[i]))                 # higher score = better (lower cost)
        w = (f[None, :] - f[:, None]).clamp_min(0) / f.min()
        return (w * torch.nn.functional.softplus(sc[None, :] - sc[:, None])).sum() / w.sum().clamp_min(1e-9)

    def regret(ids):
        with torch.no_grad():
            return np.array([(np.asarray(F[i])[int(m(T(X[i])).argmax())] - np.min(F[i])) / np.min(F[i]) for i in ids])

    rng = np.random.default_rng(seed); tr = list(tr)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        rng.shuffle(tr); m.train()
        for k in range(0, len(tr), 64):
            opt.zero_grad(); torch.stack([loss(i) for i in tr[k:k + 64]]).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(torch.stack([loss(i) for i in va]).mean())
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    m.load_state_dict(state)
    return regret(va), m


def train(a):
    from scipy.stats import wilcoxon
    d = np.load(a.data, allow_pickle=True)
    F, I = d["F"], d["inst"]
    insts = sorted(set(I)); rng = np.random.default_rng(0)
    val = set(rng.choice(insts, max(1, len(insts) // 4), replace=False))
    tr = [i for i, x in enumerate(I) if x not in val]; va = [i for i, x in enumerate(I) if x in val]
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for view in VIEWS:
        regs = []
        for sd in range(a.seeds):
            rg, m = _fit(d[view], F, tr, va, sd)
            regs.append(rg)
            if sd == 0:
                torch.save(m.state_dict(), out / f"{view}.pt")
        res[view] = np.mean(regs, 0)
        print(f"{view:7s} val regret {100*res[view].mean():.3f}%  seeds " + " ".join(f"{100*r.mean():.3f}" for r in regs), flush=True)
    res["head order (first)"] = np.array([(np.asarray(F[i])[0] - np.min(F[i])) / np.min(F[i]) for i in va])
    res["random"] = np.array([np.mean((np.asarray(F[i]) - np.min(F[i])) / np.min(F[i])) for i in va])
    for k in ("head order (first)", "random"):
        print(f"{k:18s} val regret {100*res[k].mean():.3f}%")
    vin = np.array([I[i] for i in va])
    bi = lambda v: np.array([v[vin == u].mean() for u in sorted(set(vin))])
    cmp = []
    for x, y in [("real", "parent"), ("imag", "ctrl"), ("imag", "parent"), ("real", "imag"), ("parent", "head order (first)")]:
        dl = bi(res[x]) - bi(res[y]); p = float(wilcoxon(dl).pvalue) if np.any(dl) else 1.0
        cmp.append(dict(a=x, b=y, diff_pct=100 * float(dl.mean()), better=int((dl < 0).sum()), n=len(dl), p=p))
        print(f"  {x} - {y}: {100*dl.mean():+.3f} pt  better {int((dl<0).sum())}/{len(dl)}  p={p:.3g}")
    json.dump(dict(n_train=len(tr), n_val=len(va), regret={k: 100 * float(v.mean()) for k, v in res.items()},
                   comparisons=cmp), open(out / "train.json", "w"), indent=1)


# ------------------------------------------------------------- whole dives
def _dive(A, c, s, dyn, head, rule, models, refresh=2, max_steps=400):
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, h, z, since, t0 = None, None, None, 0, time.perf_counter()
    with torch.no_grad():
        for _ in range(max_steps):
            r = s._lp_solve(lo, hi, basis)
            if not r.feasible:
                break
            basis = r.basis
            if ((A @ lo) >= 1).all():
                break
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0:
                lo = np.maximum(lo, np.round(r.x)); break
            if h is None or since >= refresh or rule != "head":
                h, z = s._encode(r.sol, lo, hi); since = 0
            since += 1
            sc = head(h[torch.as_tensor(cand)], z).numpy()
            order = cand[np.argsort(-sc, kind="stable")]
            short = order[:K]
            if rule == "head":
                j = int(order[0])
            else:
                v = _views(s, dyn, A, lo, hi, basis, r, short, h, z, need_real=(rule == "real"))
                j = int(short[int(models[rule](v[rule]).argmax())])
            lo[j] = 1.0
    x = _repair(A, c, lo > 0.5)
    return float(c @ x), time.perf_counter() - t0


def _dive_job(job):
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, rules, mdir, dyn_ckpt = job
    A, b, c = instance(tier, seed, idx); A = np.asarray(A, float)
    m, dyn, head = _load(dyn_ckpt)
    s = _solver(m, A, b, c)
    models = {}
    for v in VIEWS:
        p = Path(mdir) / f"{v}.pt"
        if p.exists():
            sd = torch.load(p, map_location="cpu")
            mm = V(sd["net.0.weight"].shape[1]); mm.load_state_dict(sd); mm.eval(); models[v] = mm
    out = dict(tier=tier, seed=seed, idx=idx, rules={})
    for rule in rules:
        cost, t = _dive(A, c, s, dyn, head, rule, models)
        out["rules"][rule] = dict(cost=cost, time=t)
    return out


def dive(a):
    from scipy.stats import wilcoxon
    jobs = [(a.tier, s, i, a.rules, a.models, a.dyn) for s in a.seeds for i in range(a.n)]
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(_dive_job, jobs), 1):
            recs.append(r)
            print(f"[{k}/{len(jobs)}] s{r['seed']}/{r['idx']} " + " ".join(f"{q}={v['cost']:.3f}" for q, v in r["rules"].items()), flush=True)
    C = {q: np.array([r["rules"][q]["cost"] for r in recs]) for q in a.rules}
    for q in a.rules:
        print(f"  {q:7s} mean cost {C[q].mean():.3f}  time {np.mean([r['rules'][q]['time'] for r in recs]):.2f}s")
    for x in a.rules:
        if x != "head":
            d = (C[x] - C["head"]) / C["head"]; p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
            print(f"  {x} vs head: {100*d.mean():+.2f}%  better {int((d<-1e-12).sum())} worse {int((d>1e-12).sum())}  p={p:.3g}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(records=recs), open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--tier", default="medium"); c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--n", type=int, default=10); c.add_argument("--dyn", default=DYN_CKPT)
    c.add_argument("--workers", type=int, default=4); c.add_argument("--out", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--seeds", type=int, default=3); t.add_argument("--outdir", required=True)
    d = sp.add_parser("dive")
    d.add_argument("--tier", default="medium"); d.add_argument("--seeds", type=int, nargs="+", required=True)
    d.add_argument("--n", type=int, default=5); d.add_argument("--rules", nargs="+", default=["head", "parent", "real", "imag", "ctrl"])
    d.add_argument("--models", required=True); d.add_argument("--dyn", default=DYN_CKPT)
    d.add_argument("--workers", type=int, default=4); d.add_argument("--out", required=True)
    a = ap.parse_args()
    {"collect": collect, "train": train, "dive": dive}[a.cmd](a)


if __name__ == "__main__":
    main()
