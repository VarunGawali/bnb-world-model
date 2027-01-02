"""
Does the latent dynamics model help a dive controller? (ablation)

collect   Along dives with a real encoding every K steps (K in {2, 4}), every
          state between refreshes is recorded with THREE representations of the
          same state and fixing history:
            real : fresh encoding of the current state (costs an encoder call)
            copy : embeddings of the last refresh (what learn_copy_rK uses)
            imag : last refresh rolled forward by the dynamics model through
                   the fixings made since (what learn_imag_rK uses)
          plus exact per-candidate features (LP value, cost, share of uncovered
          rows the column covers) and completion-cost labels F (fix candidate,
          finish with LP diving + exact repair; as collect_cc). Candidates: top-8
          by LP value plus the choices of head_cc on real / copy / imag.
          Roll-in (which candidate the dive actually takes): 50% head_cc on copy
          embeddings (the deployed controller), 25% largest LP value, 25% uniform
          among the top 3 -- so states resemble those the learned dive visits.

train     Trains the same small ranking controller (cost-weighted pairwise loss,
          as train_cc) on different inputs, several seeds each, instance-level
          train/val split, and reports the held-out regret of the top choice:
            copy         [h,z,h*z] of copy                     (no dynamics)
            imag         [h,z,h*z] of imag                     (dynamics only)
            copy+x       copy + exact features                 (no dynamics)
            imag+x       imag + exact features
            copy+imag+x  both + exact features (I2A-style: learn how to use imagination)
            copy+copy+x  same width as copy+imag+x, imag replaced by copy (capacity control)
            real         fresh encoding (reference: not free, needs an encoder call)
          The dynamics model has a worth here iff  imag+x < copy+x  and
          copy+imag+x < copy+copy+x  (lower regret) on held-out instances.

python tools/controller_ablation.py collect --tier medium --seeds 1300 --n 60 --out checkpoints/ctrl_medium.npz
python tools/controller_ablation.py train --data checkpoints/ctrl_medium.npz --out results/controller_ablation/medium.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.imagined_dive import CKPT, FRAC, Head, _continue, _solver

HEAD_CC = "results/imagined_dive/head_cc.pt"
DYN_CKPT = "checkpoints/v3dive2/phase3_best.pt"   # dive-trained dynamics (job 021)


def _feats(A, c, lo, x, cand):
    """Exact per-candidate features: LP value, cost / mean cost, share of the
    uncovered rows that the column covers."""
    unc = (A @ lo) < 1 - 1e-9
    nunc = max(1, int(unc.sum()))
    gain = A[unc][:, cand].sum(0) / nunc
    return np.stack([x[cand], c[cand] / c.mean(), gain, np.full(len(cand), nunc / A.shape[0])], 1)


def _collect_job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, topk, dyn_ckpt = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    enc_model = load_model(CKPT)
    dyn_model = load_model(dyn_ckpt) if dyn_ckpt else enc_model
    s = _solver(enc_model, A, b, c)
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    rng = np.random.default_rng(seed * 104729 + idx)
    K = int(rng.choice([2, 4]))
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, rows = None, []
    hc = zc = hi_ = zi = tok = None
    since = 0
    with torch.no_grad():
        for step in range(400):
            r = s._lp_solve(lo, hi, basis)
            if not r.feasible:
                break
            basis = r.basis
            if ((A @ lo) >= 1).all():
                break
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0:
                break
            hr, zr = s._encode(r.sol, lo, hi)
            if hc is None or since >= K:                   # refresh
                hc, zc, hi_, zi, tok, since = hr, zr, hr, zr, None, 0
            ct = torch.as_tensor(cand)
            pick = {k: int(cand[int(head(h[ct], z).argmax())])
                    for k, (h, z) in dict(real=(hr, zr), copy=(hc, zc), imag=(hi_, zi)).items()}
            if since >= 1:                                  # copy != real here: label it
                order = cand[np.argsort(-r.x[cand], kind="stable")]
                top = list(dict.fromkeys(list(order[:topk]) + list(pick.values())))
                F = np.array([_continue(A, c, s, np.where(np.arange(n) == j, 1.0, lo), basis)
                              for j in top])
                if np.ptp(F) > 1e-9:
                    t = torch.as_tensor(top)
                    rows.append(dict(
                        real=hr[t].half().numpy(), zreal=zr.half().numpy(),
                        copy=hc[t].half().numpy(), zcopy=zc.half().numpy(),
                        imag=hi_[t].half().numpy(), zimag=zi.half().numpy(),
                        x=_feats(A, c, lo, r.x, np.asarray(top)).astype(np.float32),
                        F=F, since=since, K=K, inst=f"{tier}_{seed}_{idx}"))
            u = rng.random()
            if u < 0.5:
                j = pick["copy"]
            else:
                order = cand[np.argsort(-r.x[cand], kind="stable")]
                j = int(order[0]) if u < 0.75 else int(rng.choice(order[:3]))
            # advance the imagined state through the fixing actually made
            zi, hi_, tok = dyn_model.dynamics_step_full(zi, hi_[j:j + 1], hi_, tok, 1.0)
            lo[j] = 1.0
            since += 1
    return rows


def collect(a):
    jobs = [(a.tier, s, i, a.k, a.dyn) for s in a.seeds for i in range(a.n)]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rows in enumerate(ex.map(_collect_job, jobs), 1):
            out.extend(rows)
            print(f"[{i}/{len(jobs)} {time.time()-t0:5.0f}s] {len(out)} states", flush=True)
    keys = ["real", "copy", "imag", "x", "F"]
    np.savez(a.out, **{k: np.array([r[k] for r in out], dtype=object) for k in keys},
             **{k: np.concatenate([r[k] for r in out]) for k in ["zreal", "zcopy", "zimag"]},
             since=np.array([r["since"] for r in out]), K=np.array([r["K"] for r in out]),
             inst=np.array([r["inst"] for r in out]))
    print(f"{len(out)} states from {len(jobs)} instances -> {a.out}")


# ------------------------------------------------------------------ train
ARMS = {
    "copy": (["copy"], False),
    "imag": (["imag"], False),
    "copy+x": (["copy"], True),
    "imag+x": (["imag"], True),
    "copy+imag+x": (["copy", "imag"], True),
    "copy+copy+x": (["copy", "copy"], True),
    "real": (["real"], False),
}


class Ctrl(torch.nn.Module):
    def __init__(self, n_src, use_x, H=128, nx=4):
        super().__init__()
        self.use_x = use_x
        self.net = torch.nn.Sequential(torch.nn.Linear(3 * H * n_src + (nx if use_x else 0), 128),
                                       torch.nn.ReLU(), torch.nn.Linear(128, 1))

    def forward(self, hs, zs, x):
        parts = []
        for h, z in zip(hs, zs):
            zb = z.expand(h.size(0), -1)
            parts += [h, zb, h * zb]
        if self.use_x:
            parts.append(x)
        return self.net(torch.cat(parts, -1)).squeeze(-1)


def _train_arm(d, tr, va, srcs, use_x, seed, epochs=30):
    torch.manual_seed(seed)
    m = Ctrl(len(srcs), use_x)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    T = lambda a: torch.tensor(np.asarray(a, np.float32))

    def inputs(i):
        return ([T(d[s][i]) for s in srcs], [T(d["z" + s][i:i + 1]) for s in srcs], T(d["x"][i]))

    def loss(i):
        F = T(d["F"][i]); sc = m(*inputs(i))
        w = (F[None, :] - F[:, None]).clamp_min(0) / F.min()
        return (w * torch.nn.functional.softplus(sc[None, :] - sc[:, None])).sum() / w.sum().clamp_min(1e-9)

    def regret(ids):
        with torch.no_grad():
            out = []
            for i in ids:
                F = np.asarray(d["F"][i]); out.append((F[int(m(*inputs(i)).argmax())] - F.min()) / F.min())
            return np.array(out)

    rng = np.random.default_rng(seed)
    best, state, bad = np.inf, None, 0
    tr = list(tr)
    for _ in range(epochs):
        rng.shuffle(tr)
        m.train()
        for k in range(0, len(tr), 64):
            opt.zero_grad(); torch.stack([loss(i) for i in tr[k:k + 64]]).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(torch.stack([loss(i) for i in va]).mean())
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    m.load_state_dict(state)
    return regret(va), m


def train(a):
    from scipy.stats import wilcoxon
    d = dict(np.load(a.data, allow_pickle=True))
    for f in a.extra or []:
        e = np.load(f, allow_pickle=True)
        for k in d:
            d[k] = np.concatenate([d[k], e[k]])
    I = d["inst"]
    insts = sorted(set(I))
    rng = np.random.default_rng(0)
    val = set(rng.choice(insts, max(1, len(insts) // 4), replace=False))
    tr = [i for i, x in enumerate(I) if x not in val]
    va = [i for i, x in enumerate(I) if x in val]
    F = d["F"]
    # zero-learning references on the validation states
    ref = {"largest_LP": np.array([(np.asarray(F[i])[int(np.argmax(d["x"][i][:, 0]))] - np.min(F[i])) / np.min(F[i]) for i in va])}
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    with torch.no_grad():
        for s in ("copy", "imag", "real"):
            ref[f"head_cc on {s}"] = np.array([
                (np.asarray(F[i])[int(head(torch.tensor(d[s][i].astype(np.float32)),
                                           torch.tensor(d["z" + s][i:i + 1].astype(np.float32))).argmax())]
                 - np.min(F[i])) / np.min(F[i]) for i in va])
    res = {}
    for arm in a.arms:
        srcs, ux = ARMS[arm]
        regs = []
        for sd in range(a.seeds):
            rg, mdl = _train_arm(d, tr, va, srcs, ux, sd)
            regs.append(rg)
            if sd == 0 and a.save:
                Path(a.save).mkdir(parents=True, exist_ok=True)
                torch.save(mdl.state_dict(), Path(a.save) / f"{arm}.pt")
        res[arm] = np.mean(regs, 0)                     # per-state regret averaged over seeds
        print(f"{arm:14s} val regret {100*res[arm].mean():.3f}%  seeds "
              + " ".join(f"{100*r.mean():.3f}" for r in regs), flush=True)
    for k, v in ref.items():
        print(f"{k:14s} val regret {100*v.mean():.3f}% (no training)")
    # instance-level paired comparisons
    vinst = np.array([I[i] for i in va])

    def by_inst(v):
        return np.array([v[vinst == u].mean() for u in sorted(set(vinst))])

    cmp = []
    for x, y in [("imag+x", "copy+x"), ("copy+imag+x", "copy+copy+x"), ("imag", "copy"),
                 ("copy+imag+x", "copy+x"), ("real", "copy")]:
        if x in res and y in res:
            dlt = by_inst(res[x]) - by_inst(res[y])
            p = float(wilcoxon(dlt).pvalue) if np.any(dlt) else 1.0
            cmp.append(dict(a=x, b=y, diff_pct=100 * float(dlt.mean()), better=int((dlt < 0).sum()),
                            worse=int((dlt > 0).sum()), n_inst=len(dlt), p=p))
            print(f"  {x} - {y}: {100*dlt.mean():+.3f} pt  better {int((dlt<0).sum())}/{len(dlt)}  p={p:.3g}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(n_train=len(tr), n_val=len(va), n_val_inst=len(val), seeds=a.seeds,
                   regret={k: 100 * float(v.mean()) for k, v in {**res, **ref}.items()},
                   comparisons=cmp), open(a.out, "w"), indent=1)
    print("->", a.out)


# ------------------------------------------------------------- whole dives
def _dive(A, c, s, dyn, head, rule, ctrl, refresh, topk=8, max_steps=400):
    """Whole LP-assisted dive. Learned rules see the same candidate set as in
    training (top-8 by LP value + head_cc's pick on the copy embeddings);
    embeddings: real encoding every `refresh` fixings, copy / imagined between."""
    from tools.imagined_dive import _repair
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, hc = None, None
    since, t0, encs = 0, time.perf_counter(), 0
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
            if rule == "lp":
                j = int(cand[np.argmax(r.x[cand])])
            else:
                if hc is None or since >= refresh:
                    hc, zc = s._encode(r.sol, lo, hi); encs += 1
                    hi_, zi, tok, since = hc, zc, None, 0
                ct = torch.as_tensor(cand)
                hp = int(cand[int(head(hc[ct], zc).argmax())])
                if rule == "head":
                    j = hp
                else:
                    order = cand[np.argsort(-r.x[cand], kind="stable")]
                    top = np.array(list(dict.fromkeys(list(order[:topk]) + [hp])))
                    t = torch.as_tensor(top)
                    srcs, _ = ARMS[rule]
                    src = {"copy": (hc, zc), "imag": (hi_, zi)}
                    hs = [src[k][0][t] for k in srcs]; zs = [src[k][1] for k in srcs]
                    x = torch.tensor(_feats(A, c, lo, r.x, top).astype(np.float32))
                    j = int(top[int(ctrl[rule](hs, zs, x).argmax())])
                if rule.startswith(("imag", "copy+imag")):
                    zi, hi_, tok = dyn.dynamics_step_full(zi, hi_[j:j + 1], hi_, tok, 1.0)
                since += 1
            lo[j] = 1.0
    x = _repair(A, c, lo > 0.5)
    return float(c @ x), time.perf_counter() - t0, encs


def _dive_job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, rules, mdir, refresh, dyn_ckpt = job
    A, b, c = instance(tier, seed, idx); A = np.asarray(A, float)
    m = load_model(CKPT); dyn = load_model(dyn_ckpt) if dyn_ckpt else m
    s = _solver(m, A, b, c)
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    ctrl = {}
    for r in rules:
        if r in ARMS:
            srcs, ux = ARMS[r]
            mm = Ctrl(len(srcs), ux); mm.load_state_dict(torch.load(Path(mdir) / f"{r}.pt", map_location="cpu")); mm.eval()
            ctrl[r] = mm
    out = dict(tier=tier, seed=seed, idx=idx, rules={})
    for r in rules:
        cost, t, e = _dive(A, c, s, dyn, head, r, ctrl, refresh)
        out["rules"][r] = dict(cost=cost, time=t, encodes=e)
    return out


def dive(a):
    from scipy.stats import wilcoxon
    jobs = [(a.tier, s, i, a.rules, a.models, a.refresh, a.dyn) for s in a.seeds for i in range(a.n)]
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_dive_job, jobs):
            recs.append(r)
    C = {q: np.array([r["rules"][q]["cost"] for r in recs]) for q in a.rules}
    best = np.min(np.stack(list(C.values())), 0)
    print(f"{a.tier}: {len(recs)} instances, refresh {a.refresh}")
    for q in a.rules:
        print(f"  {q:12s} gap-to-best {100*np.mean((C[q]-best)/best):.2f}%  time {np.mean([r['rules'][q]['time'] for r in recs]):.2f}s")
    cmp = []
    for x, y in [("imag+x", "copy+x"), ("copy+imag+x", "copy+copy+x"), ("copy+x", "head"), ("imag+x", "head"),
                 ("copy+imag+x", "head"), ("head", "lp")]:
        if x in C and y in C:
            dl = (C[x] - C[y]) / C[y]; p = float(wilcoxon(dl).pvalue) if np.any(dl) else 1.0
            cmp.append(dict(a=x, b=y, rel_pct=100 * float(dl.mean()), better=int((dl < -1e-12).sum()),
                            worse=int((dl > 1e-12).sum()), p=p))
            print(f"  {x} vs {y}: {100*dl.mean():+.2f}%  better {int((dl<-1e-12).sum())} worse {int((dl>1e-12).sum())}  p={p:.3g}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(records=recs, comparisons=cmp), open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--tier", default="medium"); c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--n", type=int, default=10); c.add_argument("--k", type=int, default=8)
    c.add_argument("--dyn", default=DYN_CKPT); c.add_argument("--workers", type=int, default=4)
    c.add_argument("--out", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--extra", nargs="*")
    t.add_argument("--arms", nargs="+", default=list(ARMS)); t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--out", required=True); t.add_argument("--save", default=None)
    v = sp.add_parser("dive")
    v.add_argument("--tier", default="medium"); v.add_argument("--seeds", type=int, nargs="+", required=True)
    v.add_argument("--n", type=int, default=5); v.add_argument("--models", required=True)
    v.add_argument("--rules", nargs="+", default=["lp", "head", "copy+x", "imag+x", "copy+imag+x", "copy+copy+x"])
    v.add_argument("--refresh", type=int, default=2); v.add_argument("--dyn", default=DYN_CKPT)
    v.add_argument("--workers", type=int, default=4); v.add_argument("--out", required=True)
    a = ap.parse_args()
    {"collect": collect, "train": train, "dive": dive}[a.cmd](a)


if __name__ == "__main__":
    main()
