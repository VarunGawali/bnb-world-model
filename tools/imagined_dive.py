"""
imagined_dive.py — does the latent dynamics model make a learned dive better?

A dive repeatedly fixes one fractional column to 1 and re-solves the LP (cheap,
~9 ms on medium) until the LP is integral or the fixed columns cover every row;
the same exact repair as tools/dive_baselines.py finishes the cover. Which
column to fix is chosen by a small scoring head on frozen v3 embeddings,
trained to rank columns that are 1 in a reference (SCIP) solution above the
others **within each state** (listwise CE over the state's candidates).

The encoder is the expensive call (~200 ms on medium on CPU), so the
comparison isolates what the dynamics model buys between real encodings:
  lp_k1        no model: fix the largest LP value (baseline)
  learn_root   encode once at the root; score every later state with the
               root embeddings (no update)
  learn_imag   encode once; after each fixing update (z, h) with one dynamics
               step (direction +1) and re-score
  learn_enc    re-encode every state (the slow ceiling imagination approximates)
All variants see the same real LP (candidate set and stopping rule).

    PYTHONPATH=. python tools/imagined_dive.py labels  --tier easy --seeds 1200 1201 --n 10 --out D
    PYTHONPATH=. python tools/imagined_dive.py collect --tier easy --seeds ... --labels D --out F.npz
    PYTHONPATH=. python tools/imagined_dive.py train   --data F1.npz F2.npz --out head.pt
    PYTHONPATH=. python tools/imagined_dive.py eval    --tier medium --seeds 0 2 3 --n 5 --labels D \
        --head head.pt --out results/imagined_dive/medium.json
"""

from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit  # before numpy/torch: BLAS pools size at load
if __name__ == "__main__":  # only as an entry point; importing this module changes nothing
    _threads_limit()

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

CKPT = "checkpoints/v3/joint/phase4_best.pt"
FRAC = 1e-6


# ------------------------------------------------------------------ labels
def _label_job(job):
    from tools.cut_opportunity import scip_reference
    from tools.run_benchmark import instance
    import pyscipopt
    tier, seed, idx, tl, out = job
    f = Path(out) / f"{tier}_{seed}_{idx}.npz"
    if f.exists():
        return str(f)
    A, b, c = instance(tier, seed, idx)
    m = pyscipopt.Model()
    m.hideOutput(True)
    m.setParam("limits/time", tl)
    n = A.shape[1]
    x = [m.addVar(vtype="B", obj=float(c[j])) for j in range(n)]
    for i in range(A.shape[0]):
        nz = np.flatnonzero(A[i])
        m.addCons(pyscipopt.quicksum(x[j] for j in nz) >= 1)
    m.optimize()
    sol = m.getBestSol()
    xs = np.array([round(m.getSolVal(sol, v)) for v in x], np.int8)
    assert (A @ xs >= 1).all()
    np.savez(f, x=xs, obj=float(c @ xs), optimal=m.getStatus() == "optimal")
    return str(f)


def labels(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(a.tier, s, i, a.time_limit, a.out) for s in a.seeds for i in range(a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        for p in ex.map(_label_job, jobs):
            pass
    print(f"labels for {len(jobs)} {a.tier} instances in {a.out}")


# ------------------------------------------------------------------ model
class Head(torch.nn.Module):
    def __init__(self, H=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3 * H, 128), torch.nn.ReLU(),
                                       torch.nn.Linear(128, 1))

    def forward(self, h, z):                 # h [k, H], z [1, H] -> [k]
        zb = z.expand(h.size(0), -1)
        return self.net(torch.cat([h, zb, h * zb], -1)).squeeze(-1)


def _solver(model, A, b, c, device="cpu"):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    s = NeuralBnBSolver(model, torch.device(device), SolverConfig())
    s._A, s._b, s._c = A, b, c
    s._m0, s._n = A.shape
    s._reset_instance_state()
    s._lp_init()
    return s


def _load_ref(labels_dir, tier, seed, idx):
    d = np.load(Path(labels_dir) / f"{tier}_{seed}_{idx}.npz")
    return d["x"].astype(bool), float(d["obj"]), bool(d["optimal"])


# ------------------------------------------------------------------ collect
def _collect_job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, labels_dir = job
    A, b, c = instance(tier, seed, idx)
    xstar, _, _ = _load_ref(labels_dir, tier, seed, idx)
    m = load_model(CKPT)
    s = _solver(m, A, b, c)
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
            h, z = s._encode(r.sol, lo, hi)
            y = xstar[cand]
            if y.any() and not y.all():
                rows.append(dict(h=h[cand].half().numpy(), z=z.half().numpy(), y=y,
                                 inst=f"{tier}_{seed}_{idx}"))
            # behaviour policy: largest LP value (LP diving); 30% of steps follow
            # the reference solution so states near good solutions are seen too
            j = int(cand[np.argmax(r.x[cand])])
            if np.random.default_rng(len(rows) + seed * 1000 + idx).random() < 0.3 and y.any():
                j = int(cand[y][np.argmax(r.x[cand][y])])
            lo[j] = 1.0
    return rows


def collect(a):
    jobs = [(a.tier, s, i, a.labels) for s in a.seeds for i in range(a.n)]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(_collect_job, jobs):
            out.extend(rows)
    np.savez(a.out, h=np.array([r["h"] for r in out], dtype=object),
             z=np.stack([r["z"] for r in out]), y=np.array([r["y"] for r in out], dtype=object),
             inst=np.array([r["inst"] for r in out]))
    print(f"{len(out)} states from {len(jobs)} instances -> {a.out}")


# ------------------------------------------------------------------ train
def train(a):
    H, Z, Y, I = [], [], [], []
    for f in a.data:
        d = np.load(f, allow_pickle=True)
        H += list(d["h"]); Z += list(d["z"]); Y += list(d["y"]); I += list(d["inst"])
    insts = sorted(set(I))
    rng = np.random.default_rng(0)
    val = set(rng.choice(insts, max(1, len(insts) // 5), replace=False))
    tr = [i for i, x in enumerate(I) if x not in val]
    va = [i for i, x in enumerate(I) if x in val]
    head = Head()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    def loss_on(ids):
        tot = 0.0
        for i in ids:
            h = torch.tensor(H[i].astype(np.float32)); z = torch.tensor(Z[i].astype(np.float32))
            y = torch.tensor(Y[i].astype(np.float32))
            tot = tot - (y / y.sum() * torch.log_softmax(head(h, z), 0)).sum()
        return tot / max(len(ids), 1)

    def top1(ids):
        with torch.no_grad():
            return float(np.mean([Y[i][int(head(torch.tensor(H[i].astype(np.float32)),
                                               torch.tensor(Z[i].astype(np.float32))).argmax())]
                                  for i in ids]))

    best, state, bad = np.inf, None, 0
    for ep in range(a.epochs):
        rng.shuffle(tr)
        for k in range(0, len(tr), 64):
            opt.zero_grad()
            l = loss_on(tr[k:k + 64])
            l.backward()
            opt.step()
        with torch.no_grad():
            v = float(loss_on(va))
        print(f"epoch {ep + 1}: val CE {v:.4f}  val top-1 in solution {top1(va):.3f}", flush=True)
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: t.clone() for k, t in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    head.load_state_dict(state)
    base = float(np.mean([Y[i].mean() for i in va]))
    print(f"val top-1 in solution {top1(va):.3f} (random pick {base:.3f}); "
          f"{len(tr)} train / {len(va)} val states")
    torch.save(head.state_dict(), a.out)


# ------------------------------------------------------- completion-cost labels
def _continue(A, c, s, lo, basis, max_steps=400):
    """LP dive (largest LP value) from the given fixings, then exact repair."""
    lo = lo.copy()
    hi = np.ones_like(lo)
    for _ in range(max_steps):
        r = s._lp_solve(lo, hi, basis)
        if not r.feasible:
            break
        basis = r.basis
        if ((A @ lo) >= 1).all():
            break
        cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
        if len(cand) == 0:
            lo = np.maximum(lo, np.round(r.x))
            break
        lo[int(cand[np.argmax(r.x[cand])])] = 1.0
    return float(c @ _repair(A, c, lo > 0.5))


def _collect_cc_job(job):
    """Completion-cost labels: at each visited state, the top-K candidates by LP
    value are each fixed and continued with LP diving + repair; the label is the
    final cover cost (conditional on the state actually reached)."""
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, k, every = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    m = load_model(CKPT)
    s = _solver(m, A, b, c)
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, rows = None, []
    rng = np.random.default_rng(seed * 7919 + idx)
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
            order = cand[np.argsort(-r.x[cand], kind="stable")]
            if step % every == 0 and len(order) >= 2:
                top = order[:k]
                costs = []
                for j in top:
                    lj = lo.copy()
                    lj[j] = 1.0
                    costs.append(_continue(A, c, s, lj, basis))
                costs = np.array(costs)
                if np.ptp(costs) > 1e-9:
                    h, z = s._encode(r.sol, lo, hi)
                    rows.append(dict(h=h[top].half().numpy(), z=z.half().numpy(), F=costs,
                                     inst=f"{tier}_{seed}_{idx}"))
            # behaviour: largest LP value, 30% uniform among the top 3
            j = int(order[0]) if rng.random() >= 0.3 else int(rng.choice(order[:3]))
            lo[j] = 1.0
    return rows


def collect_cc(a):
    jobs = [(a.tier, s, i, a.k, a.every) for s in a.seeds for i in range(a.n)]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(_collect_cc_job, jobs):
            out.extend(rows)
    np.savez(a.out, h=np.array([r["h"] for r in out], dtype=object),
             z=np.stack([r["z"] for r in out]), F=np.array([r["F"] for r in out], dtype=object),
             inst=np.array([r["inst"] for r in out]))
    print(f"{len(out)} labelled states from {len(jobs)} instances -> {a.out}")


def train_cc(a):
    """Cost-weighted pairwise ranking within each state:
    sum over pairs F_i < F_j of w_ij * softplus(s_j - s_i),
    w_ij = (F_j - F_i) / min F  (relative completion-cost difference)."""
    H, Z, F, I = [], [], [], []
    for f in a.data:
        d = np.load(f, allow_pickle=True)
        H += list(d["h"]); Z += list(d["z"]); F += list(d["F"]); I += list(d["inst"])
    insts = sorted(set(I))
    rng = np.random.default_rng(0)
    val = set(rng.choice(insts, max(1, len(insts) // 5), replace=False))
    tr = [i for i, x in enumerate(I) if x not in val]
    va = [i for i, x in enumerate(I) if x in val]
    head = Head()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    def state_loss(i):
        h = torch.tensor(H[i].astype(np.float32)); z = torch.tensor(Z[i].astype(np.float32))
        Fi = torch.tensor(np.asarray(F[i], np.float32))
        sc = head(h, z)
        w = (Fi[None, :] - Fi[:, None]).clamp_min(0) / Fi.min()     # w[i, j] > 0 iff F_i < F_j
        return (w * torch.nn.functional.softplus(sc[None, :] - sc[:, None])).sum() / w.sum().clamp_min(1e-9)

    def regret(ids):
        """relative completion-cost regret of the head's top choice (0 = best)."""
        with torch.no_grad():
            out = []
            for i in ids:
                sc = head(torch.tensor(H[i].astype(np.float32)), torch.tensor(Z[i].astype(np.float32)))
                Fi = np.asarray(F[i]); out.append((Fi[int(sc.argmax())] - Fi.min()) / Fi.min())
            return float(np.mean(out))

    base_first = float(np.mean([(np.asarray(F[i])[0] - np.min(F[i])) / np.min(F[i]) for i in va]))
    best, state, bad = np.inf, None, 0
    for ep in range(a.epochs):
        rng.shuffle(tr)
        for k in range(0, len(tr), 64):
            opt.zero_grad()
            l = torch.stack([state_loss(i) for i in tr[k:k + 64]]).mean()
            l.backward()
            opt.step()
        with torch.no_grad():
            v = float(torch.stack([state_loss(i) for i in va]).mean())
        print(f"epoch {ep + 1}: val rank loss {v:.4f}  val regret of top choice {100*regret(va):.2f}% "
              f"(largest-LP choice {100*base_first:.2f}%)", flush=True)
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    head.load_state_dict(state)
    print(f"final val regret {100*regret(va):.2f}% vs largest-LP {100*base_first:.2f}%; "
          f"{len(tr)} train / {len(va)} val states")
    torch.save(head.state_dict(), a.out)


# ------------------------------------------------------------- equal time
def _lp_dive_once(A, c, s, rng=None, max_steps=400):
    """One LP dive: largest LP value (rng None) or uniform among the 3 largest."""
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis = None
    for _ in range(max_steps):
        r = s._lp_solve(lo, hi, basis)
        if not r.feasible:
            break
        basis = r.basis
        if ((A @ lo) >= 1).all():
            break
        cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
        if len(cand) == 0:
            lo = np.maximum(lo, np.round(r.x))
            break
        order = cand[np.argsort(-r.x[cand], kind="stable")]
        lo[int(order[0] if rng is None else rng.choice(order[:3]))] = 1.0
    return float(c @ _repair(A, c, lo > 0.5))


def _equal_time_job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, head_path, ckpt, device, modes = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    m = load_model(ckpt).to(device)
    head = Head().to(device)
    head.load_state_dict(torch.load(head_path, map_location=device))
    head.eval()
    rec = dict(tier=tier, seed=seed, idx=idx, device=device, learned={}, lp={})
    # warm-up (CUDA context, kernels) outside the timed region
    s = _solver(m, A, b, c, device)
    with torch.no_grad():
        r = s._lp_solve(np.zeros(A.shape[1]), np.ones(A.shape[1]), None)
        s._encode(r.sol, np.zeros(A.shape[1]), np.ones(A.shape[1]))
    if device != "cpu":
        torch.cuda.synchronize()
    for mode in modes:
        s = _solver(m, A, b, c, device)
        cost, t, lps, encs, _ = _dive(A, b, c, s, m, head, mode)
        if device != "cpu":
            torch.cuda.synchronize()
        rec["learned"][mode] = dict(cost=cost, time=t, lps=lps, encodes=encs)
    # LP dives: deterministic first, then randomised restarts; record the
    # best-so-far cost after each dive with its cumulative time
    s = _solver(m, A, b, c, "cpu")
    rng = np.random.default_rng([seed, idx, 17])
    t0, best, trace = time.perf_counter(), np.inf, []
    budget = max(v["time"] for v in rec["learned"].values())
    k = 0
    while True:
        best = min(best, _lp_dive_once(A, c, s, None if k == 0 else rng))
        k += 1
        trace.append((time.perf_counter() - t0, best))
        if (trace[-1][0] >= budget and k >= 4) or k >= 200:
            break
    rec["lp"]["trace"] = trace
    return rec


def equal_time(a):
    from scipy.stats import wilcoxon
    jobs = [(t, sd, i, a.head, a.ckpt, a.device, a.modes)
            for t, seeds, n in ((a.tier, a.seeds, a.n),) for sd in seeds for i in range(n)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_equal_time_job, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))

    def lp_at(rec, budget):
        best = rec["lp"]["trace"][0][1]
        for t, bst in rec["lp"]["trace"]:
            if t <= budget:
                best = bst
        return best

    lines = [f"{a.tier}: {len(recs)} instances, learned dives on {a.device}; LP dives on CPU "
             f"(first deterministic, then randomised top-3 restarts)",
             f"{'learned mode':15s} {'mean s':>7s} {'cost':>8s} {'LP same-time cost':>18s} "
             f"{'learned better / worse':>23s} {'mean rel diff':>14s} {'p':>8s}"]
    for mode in a.modes:
        L = np.array([r["learned"][mode]["cost"] for r in recs])
        T = np.array([r["learned"][mode]["time"] for r in recs])
        E = np.array([lp_at(r, t) for r, t in zip(recs, T)])
        d = (L - E) / E
        p = wilcoxon(L - E).pvalue if np.any(L - E) else float("nan")
        lines.append(f"{mode:15s} {T.mean():7.3f} {L.mean():8.3f} {E.mean():18.3f} "
                     f"{int((L < E - 1e-9).sum()):>11d} / {int((L > E + 1e-9).sum()):<9d} "
                     f"{100*d.mean():+13.2f}% {p:8.3g}")
    b4 = np.array([r["lp"]["trace"][min(3, len(r["lp"]["trace"]) - 1)][1] for r in recs])
    t4 = np.array([r["lp"]["trace"][min(3, len(r["lp"]["trace"]) - 1)][0] for r in recs])
    t1 = np.array([r["lp"]["trace"][0][0] for r in recs])
    lines.append(f"LP single dive: mean {t1.mean():.3f} s, cost {np.mean([r['lp']['trace'][0][1] for r in recs]):.3f}; "
                 f"best of 4: mean {t4.mean():.3f} s, cost {b4.mean():.3f}")
    s = "\n".join(lines)
    out.with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


# ------------------------------------------------------------------ eval
def _repair(A, c, chosen):
    from tools.dive_baselines import repair
    return repair(A, c, chosen)


def _dive(A, b, c, s, model, head, mode, max_steps=400):
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, lps, encs, dyn = None, 0, 0, 0
    t0 = time.perf_counter()
    h = z = tok = None
    since = 0
    with torch.no_grad():
        for step in range(max_steps):
            r = s._lp_solve(lo, hi, basis)
            lps += 1
            if not r.feasible:
                break
            basis = r.basis
            if ((A @ lo) >= 1).all():
                break
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0:
                lo = np.maximum(lo, np.round(r.x))
                break
            if mode == "lp_k1":
                j = int(cand[np.argmax(r.x[cand])])
            else:
                # learn_imag_rK: real encoding every K steps, imagination between
                # learn_copy_rK: same refresh schedule, but REUSE the last real
                # embeddings in between (the no-dynamics control)
                every = (int(mode.split("_r")[1]) if mode.startswith(("learn_imag_r", "learn_copy_r"))
                         else 1 if mode == "learn_enc" else None)
                if h is None or (every is not None and since >= every):
                    h, z = s._encode(r.sol, lo, hi)
                    encs += 1
                    since, tok = 0, None
                sc = head(h[cand], z)
                j = int(cand[int(sc.argmax())])
                if mode.startswith("learn_imag"):
                    z, hn, tok = model.dynamics_step_full(z, h[j:j + 1], h, tok, 1.0)
                    h = hn
                    dyn += 1
                since += 1
            lo[j] = 1.0
    x = _repair(A, c, lo > 0.5)
    return float(c @ x), time.perf_counter() - t0, lps, encs, dyn


def _eval_job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, labels_dir, head_path, modes, ckpt = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    _, ref, opt = _load_ref(labels_dir, tier, seed, idx)
    m = load_model(ckpt)
    head = Head()
    head.load_state_dict(torch.load(head_path))
    head.eval()
    res = {}
    for mode in modes:
        s = _solver(m, A, b, c)
        cost, t, lps, encs, dyn = _dive(A, b, c, s, m, head, mode)
        res[mode] = dict(cost=cost, gap=(cost - ref) / ref, time=t, lps=lps, encodes=encs, dyn_steps=dyn)
    return dict(tier=tier, seed=seed, idx=idx, ref=ref, ref_optimal=opt, methods=res)


def evaluate(a):
    from scipy.stats import wilcoxon
    jobs = [(a.tier, s, i, a.labels, a.head, a.modes, a.ckpt) for s in a.seeds for i in range(a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_eval_job, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    lines = [f"{a.tier}: {len(recs)} instances; reference SCIP (optimal on "
             f"{sum(r['ref_optimal'] for r in recs)})",
             f"{'mode':11s} {'mean gap':>9s} {'median':>8s} {'mean s':>7s} {'LPs':>6s} {'encodes':>8s} "
             f"{'gap vs lp_k1 (p)':>18s} {'vs learn_root (p)':>18s}"]
    G = {m: np.array([r["methods"][m]["gap"] for r in recs]) for m in a.modes}
    for m in a.modes:
        def pv(ref):
            if ref not in G or ref == m or not np.any(G[m] - G[ref]):
                return "      –"
            return f"{100*np.mean(G[m]-G[ref]):+.2f} ({wilcoxon(G[m]-G[ref]).pvalue:.2g})"
        lines.append(f"{m:11s} {100*G[m].mean():8.2f}% {100*np.median(G[m]):7.2f}% "
                     f"{np.mean([r['methods'][m]['time'] for r in recs]):7.3f} "
                     f"{np.mean([r['methods'][m]['lps'] for r in recs]):6.1f} "
                     f"{np.mean([r['methods'][m]['encodes'] for r in recs]):8.1f} "
                     f"{pv('lp_k1'):>18s} {pv('learn_root'):>18s}")
    s = "\n".join(lines)
    out.with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


def _horizon_job(job):
    from scipy.stats import spearmanr
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, head_path, ckpt, checkpoints_t = job
    A, b, c = instance(tier, seed, idx)
    m = load_model(ckpt)
    head = Head()
    head.load_state_dict(torch.load(head_path))
    head.eval()
    s = _solver(m, A, b, c)
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, tok, out = None, None, []
    with torch.no_grad():
        r = s._lp_solve(lo, hi, basis)
        basis = r.basis
        h0, z0 = s._encode(r.sol, lo, hi)
        hi_, zi_ = h0, z0
        for t in range(1, max(checkpoints_t) + 1):
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0 or ((A @ lo) >= 1).all():
                break
            hr, zr = s._encode(r.sol, lo, hi)          # real state before fixing
            j = int(cand[int(head(hr[cand], zr).argmax())])   # follow the re-encoded dive
            zi_, hi_n, tok = m.dynamics_step_full(zi_, hi_[j:j + 1], hi_, tok, 1.0)
            hi_ = hi_n
            lo[j] = 1.0
            r = s._lp_solve(lo, hi, basis)
            if not r.feasible:
                break
            basis = r.basis
            if t in checkpoints_t:
                cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
                if len(cand) < 2:
                    break
                hr, zr = s._encode(r.sol, lo, hi)
                mse = lambda a, b: float(((a - b) ** 2).mean())
                sr, si, s0 = (head(x[cand], zz).numpy() for x, zz in ((hr, zr), (hi_, zi_), (h0, z0)))
                out.append(dict(t=t,
                                z_rel=mse(zi_, zr) / max(mse(z0, zr), 1e-12),
                                h_rel=mse(hi_[cand], hr[cand]) / max(mse(h0[cand], hr[cand]), 1e-12),
                                rho_imag=float(spearmanr(si, sr)[0]), rho_root=float(spearmanr(s0, sr)[0]),
                                top1_imag=bool(si.argmax() == sr.argmax()),
                                top1_root=bool(s0.argmax() == sr.argmax())))
    return out


def horizon(a):
    ts = tuple(a.steps)
    jobs = [(a.tier, s, i, a.head, a.ckpt, ts) for s in a.seeds for i in range(a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for rows in ex.map(_horizon_job, jobs) for r in rows]
    lines = [f"{a.tier}: imagined (from root) vs re-encoded state along the same dive; "
             f"rel = MSE(imagined, real) / MSE(root copy, real), < 1 beats copying",
             f"{'t':>3s} {'n':>4s} {'z rel':>7s} {'h rel':>7s} {'rho imag':>9s} {'rho root':>9s} "
             f"{'top1 imag':>10s} {'top1 root':>10s}"]
    for t in ts:
        R = [r for r in res if r["t"] == t]
        if not R:
            continue
        f = lambda k: np.nanmean([r[k] for r in R])
        lines.append(f"{t:3d} {len(R):4d} {np.median([r['z_rel'] for r in R]):7.2f} "
                     f"{np.median([r['h_rel'] for r in R]):7.2f} {f('rho_imag'):9.3f} {f('rho_root'):9.3f} "
                     f"{f('top1_imag'):10.2f} {f('top1_root'):10.2f}")
    s = "\n".join(lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out).with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("labels", "collect", "eval"):
        p = sp.add_parser(name)
        p.add_argument("--tier", default="easy")
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--n", type=int, default=10)
        p.add_argument("--workers", type=int, default=4)
        if name == "labels":
            p.add_argument("--time_limit", type=float, default=60.0)
        else:
            p.add_argument("--labels", required=True)
        p.add_argument("--out", required=True)
        if name == "eval":
            p.add_argument("--head", required=True)
            p.add_argument("--ckpt", default=CKPT,
                           help="model for embeddings / dynamics (encoder must match the head's)")
            p.add_argument("--modes", nargs="+",
                           default=["lp_k1", "learn_root", "learn_imag", "learn_enc"])
    cc = sp.add_parser("collect_cc")
    cc.add_argument("--tier", default="easy")
    cc.add_argument("--seeds", type=int, nargs="+", required=True)
    cc.add_argument("--n", type=int, default=10)
    cc.add_argument("--k", type=int, default=8)
    cc.add_argument("--every", type=int, default=1)
    cc.add_argument("--workers", type=int, default=4)
    cc.add_argument("--out", required=True)
    tc = sp.add_parser("train_cc")
    tc.add_argument("--data", nargs="+", required=True)
    tc.add_argument("--epochs", type=int, default=60)
    tc.add_argument("--out", required=True)
    et = sp.add_parser("equal_time")
    et.add_argument("--tier", default="medium")
    et.add_argument("--seeds", type=int, nargs="+", required=True)
    et.add_argument("--n", type=int, default=1)
    et.add_argument("--head", required=True)
    et.add_argument("--ckpt", default=CKPT)
    et.add_argument("--device", default="cuda")
    et.add_argument("--modes", nargs="+", default=["learn_copy_r2", "learn_copy_r4"])
    et.add_argument("--workers", type=int, default=4)
    et.add_argument("--out", required=True)
    hz = sp.add_parser("horizon")
    hz.add_argument("--tier", default="easy")
    hz.add_argument("--seeds", type=int, nargs="+", required=True)
    hz.add_argument("--n", type=int, default=10)
    hz.add_argument("--workers", type=int, default=4)
    hz.add_argument("--head", required=True)
    hz.add_argument("--ckpt", default=CKPT)
    hz.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    hz.add_argument("--out", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    {"labels": labels, "collect": collect, "train": train, "eval": evaluate,
     "horizon": horizon, "collect_cc": collect_cc, "train_cc": train_cc,
     "equal_time": equal_time}[a.cmd](a)


if __name__ == "__main__":
    main()
