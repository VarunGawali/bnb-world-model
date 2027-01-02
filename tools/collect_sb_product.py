"""Collect product strong-branching trajectories for binary Set Cover on CPU.

PYTHONPATH=. python tools/collect_sb_product.py --tier easy --seeds 1000 \
    --instances 20 --workers 4 --max_nodes 16 --check 3

The time budget is per instance. Only completed expansions become examples.
The output directory must contain trusted files (the training format uses pickle).
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Keep nested BLAS and PyTorch pools from competing with the LP workers.
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import highspy
import numpy as np
import torch

from bnb_wm.data.labels import subtree_sizes_from_tree
from bnb_wm.features import edge_arrays
from bnb_wm.solver.lp_backend import LPBackend
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from tools.run_benchmark import instance, instance_hash
from tools.sb_imitation_eval import EPS, FRAC, candidates, child_bounds, label, solve

LIMITS = {"easy": 300, "medium": 200}
RAGGED = ("var_features", "con_features", "edge_indices", "edge_values",
          "action_sets", "sb_scores", "sb_gains", "sb_infeasible")
SCALARS = {"branching_vars": np.int32, "local_branching_label": np.int32,
           "branch_dirs": np.int8, "node_ids": np.int64, "parent_ids": np.int64,
           "depths": np.int32, "dual_bounds": np.float64, "cutoffs": np.float64}


class BudgetLP(LPBackend):
    """Interrupt a whole expansion if any probe runs out of wall time."""

    def __init__(self, A, b, c, deadline):
        # HiGHS shares one thread scheduler per process: changing "threads"
        # after another Highs object has started it makes every later run
        # return an error. Reset the scheduler first (needed only when this
        # runs in a process that already used HiGHS, e.g. the test suite).
        highspy.Highs.resetGlobalScheduler(True)
        super().__init__(highspy, A, b, c)
        self.deadline = deadline
        self._model.setOptionValue("threads", 1)

    def solve(self, vlb, vub, warm_basis=None):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError
        result = super().solve(vlb, vub, warm_basis, time_limit=remaining)
        if result.status == "time_limit":
            raise TimeoutError
        return result


class _CaptureEncoder:
    """Return the solver's actual encoder inputs without running a GNN.

    bound_features = 1: record the node's local bounds in variable feature
    columns 17/18 (the layout every model trained on this data uses)."""

    bound_features = 1.0

    def __call__(self, x, edge_index, node_type, batch, edge_attr):
        n = int((node_type == 0).sum())
        return x[:n].numpy().copy(), x[n:, :5].numpy().copy()


class CaptureFeatures:
    encoder = _CaptureEncoder()


def checked_objective(A, b, c, x):
    if x is None or not np.isin(x, [0, 1]).all() or not np.all(A @ x >= b - EPS):
        raise ValueError("Invalid integer incumbent")
    return float(c @ x)


def search(A, b, c, max_nodes, time_limit=None, check=0):
    """Best-bound search. Child LPs are solved eagerly and queued by true bound."""
    deadline = time.perf_counter() + time_limit if time_limit is not None else np.inf
    solver = NeuralBnBSolver(CaptureFeatures(), torch.device("cpu"))
    solver._A, solver._b, solver._c = A, b, c
    solver._m0, solver._n = A.shape
    solver._reset_instance_state()
    solver._lp = lp = BudgetLP(A, b, c, deadline)
    probes = BudgetLP(A, b, c, deadline)
    ei, ev = edge_arrays(A)
    lo, hi = np.zeros_like(c), np.ones_like(c)
    root = solve(lp, lo, hi, None)
    if not root.feasible:
        raise ValueError("Infeasible generated Set Cover instance")
    _, incumbent = solver._primal_heuristic(root.x)
    cutoff = checked_objective(A, b, c, incumbent)
    queue = [(root.obj, 0, -1, 0, 0, lo, hi, root)]
    rows, samples = [], []
    status = "optimal"
    while queue and queue[0][0] < cutoff - EPS:
        bound, nid, pid, depth, direction, lo, hi, node = heapq.heappop(queue)
        js = candidates(node.x)
        if not len(js):
            value = checked_objective(A, b, c, node.x.round())
            if value > bound + EPS:
                raise ValueError("Near-integral LP has no certified integer closure")
            cutoff = min(cutoff, value)
            continue
        if len(rows) >= max_nodes:
            status = "node_limit"
            break
        try:
            gains, infeasible = label(probes, lo, hi, node, cutoff)
            gains = gains[js]
            scores = np.maximum(gains, EPS).prod(axis=1)
            local = int(scores.argmax())
            j = int(js[local])
            # Stage both children before committing any part of this expansion.
            children = []
            for value in (0, 1):
                lower, upper = child_bounds(lo, hi, j, value)
                child = solve(lp, lower, upper, node.basis)
                if child.feasible and child.obj < cutoff - EPS:
                    child_id = 2 * len(rows) + 1 + value
                    children.append((child.obj, child_id, nid, depth + 1,
                                     2 * value - 1, lower, upper, child))
        except TimeoutError:
            status = "time_limit"
            break

        vf, cf = solver._encode(node.sol, lo, hi)
        if len(samples) < check:
            samples.append((node.sol, lo, hi))
        rows.append(dict(var_features=vf, con_features=cf, edge_indices=ei,
                         edge_values=ev, action_sets=js, sb_scores=scores,
                         sb_gains=gains, sb_infeasible=infeasible[js], cutoffs=cutoff,
                         local_branching_label=local, branching_vars=j,
                         branch_dirs=direction, node_ids=nid, parent_ids=pid,
                         depths=depth, dual_bounds=bound))
        for child in children:
            heapq.heappush(queue, child)

    if not rows and status == "time_limit":
        raise TimeoutError("Time limit expired before the first complete label")
    data = {key: np.asarray([r[key] for r in rows], dtype=dtype)
            for key, dtype in SCALARS.items()}
    for key in RAGGED:
        # Keep one object per step even for equal shapes. Reuse static edge arrays.
        data[key] = np.empty(len(rows), dtype=object)
        data[key][:] = [r[key] for r in rows]
    ids, parents = data["node_ids"], data["parent_ids"]
    sizes = subtree_sizes_from_tree(ids, parents)
    gap = cutoff - root.obj
    norm = ((data["dual_bounds"] - root.obj) / gap if gap > EPS
            else np.zeros(len(rows)))
    # Match the existing loader's recorded-tree proxy. In a truncated search
    # this does not certify terminal leaves or complete subtree sizes.
    data.update(n_steps=len(rows), root_bound=root.obj, primal_bound=cutoff,
                norm_dual_bounds=norm.astype(np.float32), optimal_valid=status == "optimal",
                next_is_leaf=(~np.isin(ids, parents)).astype(np.float32),
                subtree_size=sizes, stop_reason=status, probe_count=probes.lp_count)
    return data, solver, samples


def check_logits(path, solver, samples, model):
    """Compare a saved trajectory with live LP solutions from the same search."""
    from bnb_wm.data.datasets import build_pyg_data
    from torch_geometric.data import Batch

    model.eval()
    solver.model = model
    max_error = 0.
    with torch.no_grad(), np.load(path, allow_pickle=True) as saved:
        features = [saved[k] for k in RAGGED[:4]]
        for i, (sol, lo, hi) in enumerate(samples):
            graph = build_pyg_data(*(array[i] for array in features))
            batch = Batch.from_data_list([graph])
            actual, _ = model(batch)
            h, z = solver._encode(sol, lo, hi)
            expected = solver._policy_scores(h, z, sol["x"])
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0.)
            max_error = max(max_error, (actual - expected).abs().max().item())
    return max_error


def collect(job):
    tier, seed, idx, directory, max_nodes, time_limit, check = job
    start = time.perf_counter()
    path = directory / f"traj_{tier}_{seed}_{idx}.npz"
    A, b, c = instance(tier, seed, idx)
    protocol = json.dumps([2, tier, seed, idx, instance_hash(A, b, c), max_nodes,
                           time_limit, FRAC, EPS, highspy.Highs().version()])
    if path.exists():
        with np.load(path) as saved:
            if str(saved["protocol"]) != protocol:
                raise ValueError(f"Incompatible existing file {path}. Use another --out.")
            return dict(file=path.name, skipped=True, nodes=int(saved["n_steps"]))

    data, solver, samples = search(A, b, c, max_nodes, time_limit, check)
    f = tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            np.savez_compressed(f, protocol=protocol, **data)
        error = None
        if samples:
            from bnb_wm.model.world_model import BnBWorldModel
            torch.manual_seed(42)
            error = check_logits(tmp, solver, samples, BnBWorldModel())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(file=path.name, nodes=data["n_steps"], seconds=time.perf_counter() - start,
                checked=len(samples), max_logit_error=error, stop=data["stop_reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=LIMITS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--instances", type=int, default=10, help="Instances per seed")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--max_nodes", type=int, help="Default 300 easy, 200 medium")
    parser.add_argument("--time_limit", type=float, help="Seconds per instance")
    parser.add_argument("--check", type=int, default=0, help="Verify logits on first N saved nodes per new file")
    parser.add_argument("--out", type=Path, default=Path("data/sb_product"))
    args = parser.parse_args()
    if min(args.seeds) < 1000 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct training seeds >= 1000")
    limit = LIMITS[args.tier] if args.max_nodes is None else args.max_nodes
    if args.instances < 1 or limit < 1 or args.check < 0:
        parser.error("Instances and max_nodes must be positive and check nonnegative")
    if args.time_limit is not None and not 0 < args.time_limit < np.inf:
        parser.error("Time limit must be finite and positive")
    directory = args.out / args.tier
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(args.tier, seed, i, directory, limit, args.time_limit, args.check)
            for seed in args.seeds for i in range(args.instances)]
    start = time.perf_counter()
    nodes = skipped = 0
    seconds = 0.
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for row in pool.map(collect, jobs):
            print(json.dumps(row), flush=True)
            if row.get("skipped"):
                skipped += 1
            else:
                nodes += row["nodes"]
                seconds += row["seconds"]
    print(json.dumps(dict(tier=args.tier, new_nodes=nodes, skipped=skipped,
                          worker_seconds=seconds, wall_seconds=time.perf_counter() - start,
                          nodes_per_worker_second=nodes / seconds if seconds else None)))


if __name__ == "__main__":
    main()
