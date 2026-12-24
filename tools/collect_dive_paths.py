"""
collect_dive_paths.py — dive trajectories for training the dynamics model on
the transitions a dive actually makes (long chains of fixings to 1).

Per instance, several dives start from the root LP. A dive repeatedly fixes
one fractional column to 1 and re-solves the LP until the LP is integral or
the fixed columns cover every row. Behaviours (one dive each):
  largest   fix the largest LP value
  top3_a/b  pick uniformly among the 3 largest LP values (two seeds)
  sampled   sample a fractional column with probability ∝ x
Features are captured from the solver's own `_encode` (same capture as
tools/collect_sb_product.py), so training and inference see identical inputs.

Output: one `traj_dive_<tier>_<seed>_<idx>.npz` per instance in the
trajectory schema RawSequenceDataset reads: var/con features, edges,
`branching_vars` (column fixed at that node), `branch_dirs` (incoming
direction, +1; root 0), `node_ids` / `parent_ids` (root 0 / -1; all dives
share the root), `depths`, `dual_bounds` (node LP), `root_bound`,
`primal_bound` (best repaired dive cost), `norm_dual_bounds`, `n_steps`.

    PYTHONPATH=. python tools/collect_dive_paths.py --tier easy --seeds 1400 1401 \
        --instances 10 --out data/dive_paths
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

FRAC = 1e-6
BEHAVIOURS = ("largest", "top3_a", "top3_b", "sampled")


def _pick(x, cand, behaviour, rng):
    order = cand[np.argsort(-x[cand], kind="stable")]
    if behaviour == "largest":
        return int(order[0])
    if behaviour.startswith("top3"):
        return int(rng.choice(order[:3]))
    p = x[cand] / x[cand].sum()
    return int(rng.choice(cand, p=p))


def run(job):
    from bnb_wm.features import edge_arrays
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    from tools.collect_sb_product import CaptureFeatures
    from tools.dive_baselines import repair
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, out, max_steps = job
    path = Path(out) / tier / f"traj_dive_{tier}_{seed}_{idx}.npz"
    if path.exists():
        return dict(file=path.name, skipped=True)
    t0 = time.perf_counter()
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    s = NeuralBnBSolver(CaptureFeatures(), torch.device("cpu"))
    s._A, s._b, s._c = A, b, c
    s._m0, s._n = A.shape
    s._reset_instance_state()
    s._lp_init()
    ei, ev = edge_arrays(A)
    n = A.shape[1]
    rows, best = [], np.inf
    root_lp = None
    for k, beh in enumerate(BEHAVIOURS):
        rng = np.random.default_rng(seed * 100003 + idx * 101 + k)
        lo, hi = np.zeros(n), np.ones(n)
        basis, parent, depth = None, None, 0
        for _ in range(max_steps):
            r = s._lp_solve(lo, hi, basis)
            if not r.feasible:
                break
            basis = r.basis
            if root_lp is None:
                root_lp = float(r.obj)
            covered = ((A @ lo) >= 1).all()
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if covered or len(cand) == 0:
                break
            j = _pick(r.x, cand, beh, rng)
            if depth == 0 and k > 0:
                # all dives share the root node recorded by the first dive
                parent = 0
                lo[j] = 1.0
                depth = 1
                continue
            vf, cf = s._encode(r.sol, lo, hi)
            nid = len(rows)
            rows.append(dict(var_features=vf, con_features=cf, node_id=nid,
                             parent_id=-1 if parent is None else parent,
                             branch_dir=0 if parent is None else 1, depth=depth,
                             bound=float(r.obj), branching_var=j))
            parent, depth = nid, depth + 1
            lo[j] = 1.0
        x = repair(A, c, lo > 0.5)
        best = min(best, float(c @ x))
    T = len(rows)
    gap = best - root_lp
    data = dict(
        n_steps=np.int64(T),
        var_features=np.empty(T, object), con_features=np.empty(T, object),
        edge_indices=np.empty(T, object), edge_values=np.empty(T, object),
        branching_vars=np.array([r["branching_var"] for r in rows], np.int64),
        branch_dirs=np.array([r["branch_dir"] for r in rows], np.int8),
        node_ids=np.array([r["node_id"] for r in rows], np.int64),
        parent_ids=np.array([r["parent_id"] for r in rows], np.int64),
        depths=np.array([r["depth"] for r in rows], np.int64),
        dual_bounds=np.array([r["bound"] for r in rows], np.float64),
        root_bound=np.float64(root_lp), primal_bound=np.float64(best),
        optimal_valid=np.bool_(False),
        norm_dual_bounds=(((np.array([r["bound"] for r in rows]) - root_lp) / gap)
                          if gap > 1e-9 else np.zeros(T)).astype(np.float32),
        protocol=json.dumps([1, tier, seed, idx, max_steps, BEHAVIOURS]))
    data["var_features"][:] = [r["var_features"] for r in rows]
    data["con_features"][:] = [r["con_features"] for r in rows]
    data["edge_indices"][:] = [ei] * T
    data["edge_values"][:] = [ev] * T
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.rename(path)
    return dict(file=path.name, nodes=T, best=best, seconds=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/dive_paths")
    a = ap.parse_args()
    jobs = [(a.tier, s, i, a.out, a.max_steps) for s in a.seeds for i in range(a.instances)]
    t0, nodes = time.perf_counter(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run, jobs):
            nodes += r.get("nodes", 0)
    print(json.dumps({"tier": a.tier, "instances": len(jobs), "nodes": nodes,
                      "wall_seconds": round(time.perf_counter() - t0, 1)}))


if __name__ == "__main__":
    main()
