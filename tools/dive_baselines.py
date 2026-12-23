"""
dive_baselines.py — model-free primal baselines for imagined diving on Set Cover.

Every method ends with the same exact repair: cover any uncovered row
greedily (min cost / newly covered rows), then remove redundant columns
(most expensive first). The returned cover is checked (A x >= 1).

  greedy      greedy cover from scratch (no LP)
  round       root LP, fix every x >= 0.5 to 1, repair
  dive_k{K}   LP diving: solve the LP under the current fixings, fix the K
              fractional columns with the largest x to 1 (columns already at 1
              stay), re-solve; stop when the LP is integral or every row is
              covered by fixed columns; repair. K = 1 is full LP diving; larger
              K skips LP solves (SCIP-style), which is what imagined diving must
              beat with learned decisions between LP refreshes.

Reports cost, primal gap to a SCIP reference, time and LP solves per method.

    PYTHONPATH=. python tools/dive_baselines.py --tier easy --seeds 0 2 3 \
        --n_instances 10 --out results/dive_baselines/easy.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FRAC = 1e-6


def repair(A, c, chosen):
    """Greedy completion + redundancy removal. chosen: bool [n] (modified copy)."""
    x = chosen.copy()
    cov = A @ x
    while (cov < 1).any():
        unc = cov < 1
        gain = A[unc].sum(0)
        ratio = np.where(gain > 0, c / np.maximum(gain, 1), np.inf)
        j = int(np.argmin(ratio))
        x[j] = True
        cov += A[:, j]
    for j in np.argsort(-c):
        if x[j] and (cov - A[:, j] >= 1).all():
            x[j] = False
            cov -= A[:, j]
    assert (A @ x >= 1).all()
    return x


def dive(A, b, c, K, lp_factory, max_lps=10_000):
    lp = lp_factory()
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, lps = None, 0
    while lps < max_lps:
        r = lp.solve(lo, hi, basis)
        lps += 1
        if not r.feasible:            # cannot happen when only fixing to 1
            break
        basis = r.basis
        x = r.x
        if ((A @ lo) >= 1).all():
            break
        frac = np.flatnonzero((x > FRAC) & (x < 1 - FRAC) & (lo < 0.5))
        if len(frac) == 0:            # LP integral: x itself is a cover
            lo = np.maximum(lo, np.round(x))
            break
        pick = frac[np.argsort(-x[frac], kind="stable")[:K]]
        lo[pick] = 1.0
    return repair(A, c, lo > 0.5), lps


def run(job):
    import highspy
    from bnb_wm.solver.lp_backend import LPBackend
    from tools.cut_opportunity import scip_reference
    from tools.run_benchmark import instance
    tier, seed, idx, ks, ref_tl = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    rec = {"tier": tier, "seed": seed, "idx": idx}
    rec["ref_obj"], rec["ref_optimal"] = scip_reference(A, b, c, ref_tl)
    factory = lambda: LPBackend(highspy, A, b, c)
    res = {}
    t = time.perf_counter()
    x = repair(A, c, np.zeros(A.shape[1], bool))
    res["greedy"] = {"cost": float(c @ x), "time": time.perf_counter() - t, "lps": 0}
    t = time.perf_counter()
    r = factory().solve(np.zeros(A.shape[1]), np.ones(A.shape[1]), None)
    x = repair(A, c, r.x >= 0.5)
    res["round"] = {"cost": float(c @ x), "time": time.perf_counter() - t, "lps": 1,
                    "root_lp": float(r.obj)}
    for K in ks:
        t = time.perf_counter()
        x, lps = dive(A, b, c, K, factory)
        res[f"dive_k{K}"] = {"cost": float(c @ x), "time": time.perf_counter() - t, "lps": lps}
    ref = rec["ref_obj"]
    for v in res.values():
        v["gap"] = (v["cost"] - ref) / ref if ref else None
    rec["methods"] = res
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=10)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--ref_time", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, s, i, a.ks, a.ref_time) for s in a.seeds for i in range(a.n_instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    names = list(recs[0]["methods"])
    lines = [f"{a.tier}: {len(recs)} instances; reference SCIP {a.ref_time:.0f}s "
             f"(optimal on {sum(bool(r['ref_optimal']) for r in recs)})",
             f"{'method':10s} {'mean gap':>9s} {'median':>8s} {'best on':>8s} {'mean time s':>12s} {'mean LPs':>9s}"]
    best = [min(r["methods"][m]["cost"] for m in names) for r in recs]
    for m in names:
        g = [r["methods"][m]["gap"] for r in recs]
        lines.append(f"{m:10s} {100*np.mean(g):8.2f}% {100*np.median(g):7.2f}% "
                     f"{sum(r['methods'][m]['cost'] <= bb + 1e-9 for r, bb in zip(recs, best)):5d}/{len(recs)} "
                     f"{np.mean([r['methods'][m]['time'] for r in recs]):12.3f} "
                     f"{np.mean([r['methods'][m]['lps'] for r in recs]):9.1f}")
    s = "\n".join(lines)
    out.with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


if __name__ == "__main__":
    main()
