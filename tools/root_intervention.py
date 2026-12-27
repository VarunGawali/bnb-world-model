"""
CPU test 1 — does one early branching intervention change persistent work?

Medium hybrid (v3 at depth <= 6, PC-0 below), no cuts/dives, 2,000 nodes,
identical root incumbent. Six arms per instance (fresh solver each):
  A  unchanged v3 (control)
  B  root: v3 rank 2            C  root: v3 rank 5
  D  root: exact product-SB winner over all fractional root candidates
     (probes on an isolated, state-cleared HiGHS object; not ordinary work)
  E  first processed node at depth == deep_depth: v3 rank 2 (root unchanged)
  F  same node: v3 rank 5
Portfolios with equal selection opportunity: root = best of {A,B,C},
deep (perturbation control) = best of {A,E,F}; D evaluated on its own.

Per processed node we log (nodes, global LB, incumbent, open, cumulative
ordinary LP iterations, time). Solver code is untouched: forcing is done by a
subclass hook on _select_branch_var; logging by wrapping _lp_solve and a
per-iteration trace.

python tools/root_intervention.py --seeds 750030 ... --out results/root_intervention/medium.jsonl
"""
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

CKPT = "checkpoints/v3/joint/phase4_best.pt"
ARMS = {"A": None, "B": ("root", 2), "C": ("root", 5), "D": ("root", "sb"),
        "E": ("deep", 2), "F": ("deep", 5)}


def make_solver(model, force, deep_depth, node_limit, time_limit):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver

    class Forced(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            self._iter_log = []
            self._force_done = False
            self._force_info = {}

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            self._iter_log.append(int(getattr(self._lp, "lp_iters", 0)))
            return r

        def _select_branch_var(self, h_vars, z, x_lp, frac_idx, node, leaf_prob):
            v, tok = super()._select_branch_var(h_vars, z, x_lp, frac_idx, node, leaf_prob)
            if force is None or self._force_done:
                return v, tok
            where, k = force
            hit = (where == "root" and node.depth == 0) or (where == "deep" and node.depth == deep_depth)
            if not hit:
                return v, tok
            self._force_done = True
            sc = self._last_policy_scores[torch.as_tensor(frac_idx)].cpu().numpy()
            order = frac_idx[np.argsort(-sc, kind="stable")]
            if k == "sb":
                new = self._root_sb(node, frac_idx)
            else:
                new = int(order[min(k, len(order)) - 1])
            self._force_info = dict(node_index=len(self._iter_log), depth=int(node.depth),
                                    v3_choice=int(v), forced=int(new),
                                    forced_v3_rank=int(np.flatnonzero(order == new)[0]) + 1,
                                    n_frac=int(len(frac_idx)))
            return new, tok

        def _root_sb(self, node, frac_idx):
            r0, st0 = self._spec_lp(node.var_lb, node.var_ub, None)
            v0, best, bj = r0.obj, -1.0, int(frac_idx[0])
            for j in frac_idx:
                g = []
                for up in (True, False):
                    lb, ub = node.var_lb.copy(), node.var_ub.copy()
                    if up:
                        lb[j] = 1.0
                    else:
                        ub[j] = 0.0
                    r, st = self._spec_lp(lb, ub, r0.basis)
                    g.append(1e6 if st == "infeasible" else (max(r.obj - v0, 1e-6) if st == "ok" else np.nan))
                if np.isnan(g).any():
                    continue
                if g[0] * g[1] > best:
                    best, bj = g[0] * g[1], int(j)
            return bj

    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=6, cut_mode="none",
                       size_weight=0.0, ctg_weight=0.0, trace_every=1e-9,
                       time_limit=time_limit, node_limit=node_limit)
    return Forced(model, torch.device("cpu"), cfg)


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    torch.set_num_threads(1)
    tier, seed, arm, deep_depth, node_limit = job
    A, b, c = instance(tier, seed, 0)
    m = load_model(CKPT)
    s = make_solver(m, ARMS[arm], deep_depth, node_limit, 1800.0)
    t0 = time.perf_counter()
    r = s.solve(A, b, c)
    d = r.diagnostics or {}
    tr = d.get("trace", [])
    it = s._iter_log
    # one row per processed node count: [nodes, lb, ub, open, iters, t]
    log, seen = [], -1
    for t, n, ub, lb, op in tr:
        if n != seen:
            log.append([n, lb, ub, op, it[n - 1] if 0 < n <= len(it) else 0, t])
            seen = n
    return dict(tier=tier, seed=seed, arm=arm, sha=instance_hash(A, b, c), nodes=int(r.n_nodes),
                bound=d.get("global_lb"), obj=float(r.objective) if np.isfinite(r.objective) else None,
                wall=time.perf_counter() - t0, lp_iters=d.get("lp_iters_total"),
                spec_lp=d.get("spec_lp", 0), spec_iters=d.get("spec_iters", 0),
                model_time=float(sum(v for k, v in s._timing.items() if k != "lp")),
                force=s._force_info, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--deep_depth", type=int, default=6)
    ap.add_argument("--node_limit", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line); done.add((r["seed"], r["arm"]))
    jobs = [(a.tier, sd, arm, a.deep_depth, a.node_limit) for sd in a.seeds for arm in a.arms
            if (sd, arm) not in done]
    print(f"{len(jobs)} jobs ({len(done)} done)", flush=True)
    with Pool(a.workers) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(_job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["seed"], r["arm"], r["nodes"], round(r["bound"], 4), round(r["wall"]), r["force"], flush=True)


if __name__ == "__main__":
    main()
