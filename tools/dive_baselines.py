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

Optional --directed-fixes N adds directed_k{K}: at most N nearest-rounding
fixings (most fractional first), protecting the last cover of each row.
Repair under the locks at the root and every refresh. Retain the best cover.
The default dive_k methods keep their single final, unrestricted repair.

Report cost, gap to a SCIP or saved optimum, time and LP solves per method.

    PYTHONPATH=. python tools/dive_baselines.py --tier easy --seeds 0 2 3 \
        --n_instances 10 --out results/dive_baselines/easy.json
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

FRAC = 1e-6


def repair(A, c, chosen, lo=None, hi=None):
    """Greedy completion + redundancy removal. chosen: bool [n] (modified copy)."""
    x = np.array(chosen, dtype=bool, copy=True)
    if lo is not None:
        x[lo == 1] = True
        x[hi == 0] = False
    cov = A @ x
    while (cov < 1).any():
        unc = cov < 1
        gain = A[unc].sum(0)
        ratio = np.where(gain > 0, c / np.maximum(gain, 1), np.inf)
        if hi is not None:
            ratio[hi == 0] = np.inf
        j = int(np.argmin(ratio))
        if not np.isfinite(ratio[j]):
            raise ValueError("locks leave a row uncoverable")
        x[j] = True
        cov += A[:, j]
    for j in np.argsort(-c):
        if x[j] and (lo is None or lo[j] == 0) and (cov - A[:, j] >= 1).all():
            x[j] = False
            cov -= A[:, j]
    if not (A @ x >= 1).all() or (lo is not None and ((x < lo) | (x > hi)).any()):
        raise ValueError("repair violated a covering row or lock")
    return x


def dive(A, b, c, K, lp_factory, max_lps=10_000):
    lp = lp_factory()
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, lps = None, 0
    while lps < max_lps:
        r = lp.solve(lo, hi, basis)
        lps += 1
        if not r.feasible or r.status != "optimal":
            raise RuntimeError(f"dive LP failed: {r.status}")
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


def fix_block(A, x, lo, hi, count):
    """Fix free fractionals nearest to 0.5 first, using one stale LP vector."""
    frac = np.minimum(x, 1 - x)
    candidates = np.flatnonzero((lo < hi) & (frac > 1e-4))
    ordered = candidates[np.argsort(-frac[candidates], kind="stable")[:count]]
    # A @ hi counts all remaining covering options, including fixed ones.
    available = A @ hi
    for j in ordered:
        if x[j] >= 0.5 or np.any(available - A[:, j] < 1):
            lo[j] = 1
        else:
            hi[j] = 0
            available -= A[:, j]
    return len(ordered)


def directed_dive(A, c, k, factory, max_fixes):
    """Evaluate stopping at every LP anchor. Later locks never invalidate an incumbent."""
    start = time.perf_counter()
    lp = factory()
    lo, hi = np.zeros(len(c)), np.ones(len(c))
    basis, fixes, best, trace = None, 0, np.inf, []
    while True:
        r = lp.solve(lo, hi, basis)
        if not r.feasible or r.status != "optimal":
            raise RuntimeError(f"directed dive LP failed: {r.status}")
        basis = r.basis
        x = repair(A, c, r.x >= 0.5, lo, hi)
        cost = float(c @ x)
        if cost < best:
            solution, best = x, cost
            trace.append([time.perf_counter() - start, fixes, cost])
        if fixes >= max_fixes:
            break
        made = fix_block(A, r.x, lo, hi, min(k, max_fixes - fixes))
        if not made:
            break
        fixes += made
    return solution, dict(cost=best, time=time.perf_counter() - start,
                          lps=lp.lp_count, fixes=fixes, trace=trace)


def load_references(path):
    refs = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = (r["tier"], r["seed"], r["idx"])
        if (key in refs or r["status"] != "optimal" or not r.get("obj")
                or not np.isfinite(r["obj"]) or r["obj"] <= 0
                or not r["diagnostics"].get("incumbent_feasible")):
            raise ValueError(f"expected one verified optimum per instance: {key}")
        refs[key] = (r["instance_sha"], r["obj"])
    return refs


def run(job):
    import highspy
    from bnb_wm.solver.lp_backend import LPBackend
    from tools.cut_opportunity import scip_reference
    from tools.run_benchmark import instance, instance_hash
    tier, seed, idx, ks, ref_tl, saved, max_fixes = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    rec = {"tier": tier, "seed": seed, "idx": idx, "instance_sha": instance_hash(A, b, c)}
    if saved is not None:
        if saved[0] != rec["instance_sha"]:
            raise ValueError(f"reference instance mismatch: {rec}")
        rec["ref_obj"], rec["ref_optimal"] = saved[1], True
    else:
        rec["ref_obj"], rec["ref_optimal"] = scip_reference(A, b, c, ref_tl)
        if rec["ref_obj"] is None:
            raise RuntimeError(f"no feasible SCIP reference for {rec}")
    factory = lambda: LPBackend(highspy, A, b, c)
    res = {}
    t = time.perf_counter()
    x = repair(A, c, np.zeros(A.shape[1], bool))
    res["greedy"] = {"cost": float(c @ x), "time": time.perf_counter() - t, "lps": 0}
    res["greedy"]["solution_ones"] = np.flatnonzero(x).tolist()
    t = time.perf_counter()
    r = factory().solve(np.zeros(A.shape[1]), np.ones(A.shape[1]), None)
    if not r.feasible or r.status != "optimal":
        raise RuntimeError(f"root LP failed: {r.status}")
    x = repair(A, c, r.x >= 0.5)
    res["round"] = {"cost": float(c @ x), "time": time.perf_counter() - t, "lps": 1,
                    "root_lp": float(r.obj)}
    res["round"]["solution_ones"] = np.flatnonzero(x).tolist()
    for K in ks:
        t = time.perf_counter()
        x, lps = dive(A, b, c, K, factory)
        res[f"dive_k{K}"] = {"cost": float(c @ x), "time": time.perf_counter() - t, "lps": lps}
        res[f"dive_k{K}"]["solution_ones"] = np.flatnonzero(x).tolist()
        if max_fixes:
            x, result = directed_dive(A, c, K, factory, max_fixes)
            result["solution_ones"] = np.flatnonzero(x).tolist()
            res[f"directed_k{K}"] = result
    ref = rec["ref_obj"]
    for v in res.values():
        if rec["ref_optimal"] and v["cost"] < ref - 1e-6:
            raise ValueError("cover beats reference optimum")
        v["gap"] = (v["cost"] - ref) / ref
    rec["methods"] = res
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=10)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--ref_time", type=float, default=60.0)
    ap.add_argument("--reference", help="verified optimal benchmark JSONL instead of SCIP")
    ap.add_argument("--directed-fixes", type=int, default=0, help="also run bounded directed dives")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.directed_fixes < 0 or min(a.ks) < 1 or a.n_instances < 1:
        ap.error("expected positive K and instance count, nonnegative directed fixings")
    refs = load_references(a.reference) if a.reference else None
    jobs = [(a.tier, s, i, a.ks, a.ref_time,
             refs[a.tier, s, i] if refs is not None else None, a.directed_fixes)
            for s in a.seeds for i in range(a.n_instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    names = list(recs[0]["methods"])
    source = a.reference or f"SCIP {a.ref_time:.0f}s"
    lines = [f"{a.tier}: {len(recs)} instances, reference {source} "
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
