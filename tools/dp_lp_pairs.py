"""Replay A3 and DP LP sequences in interleaved order, without inference."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from unittest.mock import patch

from bnb_wm.threads import limit, runtime_info, check

if __name__ == "__main__":
    os.environ["BNB_THREADS"] = "1"
    os.environ["BNB_BASIS_MODE"] = "parent"
    limit()

import highspy
import numpy as np

from bnb_wm.solver.lp_backend import LPBackend
from tools.run_benchmark import instance


def record(trace):
    original = LPBackend.solve

    def solve(lp, vlb, vub, warm_basis=None, time_limit=1e30):
        if lp.basis_mode != "parent":
            raise ValueError("Parent basis required")
        result = original(lp, vlb, vub, warm_basis, time_limit=time_limit)
        basis = None if warm_basis is None else tuple(list(x) for x in warm_basis)
        trace.append((vlb.copy(), vub.copy(), basis, result.status, result.obj, lp.lp_iters))
        return result

    return patch.object(LPBackend, "solve", solve)


def capture(seed, arm, archived):
    from tools.latent_prop_solver import _job
    opts = {"anchor": 3}
    if arm == "DP":
        opts.update(shallow_rerank="dp", rerank_k=3)
    trace = []
    with record(trace):
        run = _job(("medium", seed, "P2", 2000, 600, opts))
    if (run["sha"] != archived["sha"] or len(trace) != 2000 or
            [r[:5] for r in run["log"]] != [r[:5] for r in archived["log"]]):
        raise ValueError(f"Capture diverged on {seed} {arm}, {len(trace)} calls")
    return trace


def replay(problem, traces, reverse):
    # Each tree has its own persistent LP. Preserve its order and installed bases.
    lp = [LPBackend(highspy, *problem, basis_mode="parent") for _ in traces]
    if reverse:
        lp.reverse()
    info = runtime_info(lp[0]._model)
    if check(info) or info["highs_threads"] != 1:
        raise RuntimeError(info)
    if len(traces[0]) != len(traces[1]):
        raise ValueError("Unpaired traces")
    for i in range(len(traces[0])):
        first = (i + reverse) % 2
        for j in (first, 1-first):
            lb, ub, basis, status, obj, iters = traces[j][i]
            r = lp[j].solve(lb, ub, basis)
            if (r.status != status or (r.feasible and not np.isclose(r.obj, obj, atol=1e-7, rtol=0))
                    or lp[j].lp_iters != iters or lp[j].basis_counts["rejected"]
                    or lp[j].cold_retries):
                raise ValueError(f"LP replay diverged at tree {j}, solve {i}")
    a, b = lp
    return dict(seconds=[a.lp_time, b.lp_time], iterations=[a.lp_iters, b.lp_iters],
                delta_s=b.lp_time-a.lp_time,
                residual_s=b.lp_time-a.lp_time*b.lp_iters/a.lp_iters, threads=info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Identical LP streams, no weights")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(750500,750508)))
    args = ap.parse_args()
    if args.smoke:
        problem = instance("medium", 1600, 0)
        lp = LPBackend(highspy, *problem)
        trace = []
        with record(trace):
            lo, hi = np.zeros(lp.n), np.ones(lp.n)
            root = lp.solve(lo, hi, None)
            for j in np.flatnonzero((root.x > 1e-6) & (root.x < 1-1e-6))[:8]:
                hi[j] = 0
                lp.solve(lo, hi, root.basis)
                hi[j] = 1
        if len(trace) != 9:
            raise ValueError("Incomplete smoke")
        for reverse in (0, 1):
            print(json.dumps(dict(smoke=True, reverse=reverse, **replay(problem,[trace, trace],reverse))))
        return
    from bnb_wm.threads import torch_threads
    torch_threads(1)
    path = Path("results/interventions/dp_fast_replay.jsonl")
    archived = {(r["seed"], r["arm"]): r for r in map(json.loads, path.read_text().splitlines())}
    results = []
    for seed in args.seeds:
        problem = instance("medium", seed, 0)
        traces = [capture(seed, arm, archived[seed,arm]) for arm in ("A3", "DP")]
        pair = []
        for reverse in (0, 1):
            row = replay(problem, traces, reverse)
            pair.append(row)
            print(json.dumps(dict(seed=seed, reverse=reverse, **row)), flush=True)
        results.append(pair)
    for key in ("delta_s", "residual_s"):
        values = [mean(r[key] for r in pair) for pair in results]
        print(key, "mean", mean(values), "median", median(values),
              "positive in both orders", sum(min(r[key] for r in pair)>0 for pair in results),
              "of", len(results), file=sys.stderr)


if __name__ == "__main__":
    main()
