"""
CPU test 2 — macro-action (branching-strategy) headroom.

A strategy is a per-node branching rule executed over a window of processed
nodes. Strategies (per node, by depth):
  P0  PC-0 everywhere
  P1  v3 at depth <= 3, PC-0 below
  P2  v3 at depth <= 6, PC-0 below            (base = current hybrid)
  P3  v3 at every depth
  P4  exact product SB over v3's top-5 at every depth (isolated probes)
  P5a/P5b  uniform random among v3's top-5 at every depth (seeds 1/2)
           — perturbation control with the same encoder use as P3

Runs (each deterministic, fresh solver; the shared prefix is replayed):
  fixed:   one strategy for the whole run (P0, P1, P2, P3, P4, P5a)
  switch:  base P2 up to checkpoint c, strategy S for nodes c+1..c+H, then P2
           again up to the node limit; (c, H) in {(0,64), (0,256), (128,128),
           (500,256)}, S in {P0, P1, P3, P4, P5a, P5b}
Per processed node we log: nodes, global LB, incumbent, open count,
cumulative ordinary LP iterations, time; and per expansion: depth, whether
the encoder was used, the chosen variable and PC-0's choice at that node.

Strategy switching is done by setting cfg.neural_max_depth / shallow_rerank /
rerank_seed before each node's LP is solved (solver code untouched).

python tools/macro_action.py --seeds 750040 ... --out results/macro_action/medium.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit  # before numpy/torch: BLAS pools size at load
if __name__ == "__main__":  # only as an entry point; importing this module changes nothing
    _threads_limit()
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

CKPT = "checkpoints/v3/joint/phase4_best.pt"
BIG = 10 ** 6
STRAT = {  # neural_max_depth, shallow_rerank, rerank_seed
    "P0": (-1, "none", 12345), "P1": (3, "none", 12345), "P2": (6, "none", 12345),
    "P3": (BIG, "none", 12345), "P4": (BIG, "sb", 12345),
    "P5a": (BIG, "rand_top5", 1), "P5b": (BIG, "rand_top5", 2)}
WINDOWS = [(0, 64), (0, 256), (128, 128), (500, 256)]
SWITCH = ["P0", "P1", "P3", "P4", "P5a", "P5b"]
FIXED = ["P0", "P1", "P2", "P3", "P4", "P5a"]


def run_spec(spec):
    """spec = ("fixed", S) or ("switch", S, c, H) -> strategy for node index k (1-based)."""
    if spec[0] == "fixed":
        return lambda k: spec[1]
    _, s, c, h = spec
    return lambda k: s if c < k <= c + h else "P2"


def make_solver(model, spec, node_limit):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    strat_of = run_spec(spec)

    class Macro(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            self._iter_log, self._exp_log = [], []
            self._cur = None

        def _set(self, k):
            s = strat_of(k)
            if s != self._cur:
                d, rr, seed = STRAT[s]
                self.cfg.neural_max_depth, self.cfg.shallow_rerank = d, rr
                if seed != self.cfg.rerank_seed:
                    self.cfg.rerank_seed, self._rerank_rng = seed, None
                self._cur = s

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            self._iter_log.append(int(getattr(self._lp, "lp_iters", 0)))
            self._set(len(self._iter_log))          # strategy for the node now being processed
            return r

        def _push_children(self, heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id):
            frac = np.where((lp.x > 1e-4) & (lp.x < 1 - 1e-4))[0]
            pc = int(frac[int(np.argmax(self._pc.scores(frac, lp.x)))]) if len(frac) else -1
            self._exp_log.append([len(self._iter_log), int(node.depth), int(z is not None),
                                  int(branch_var), pc, self._cur])
            return super()._push_children(heap, node, branch_var, lp, global_ub, z, h_vars,
                                          child_tokens, next_id)

    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=6, cut_mode="none",
                       size_weight=0.0, ctg_weight=0.0, trace_every=1e-9,
                       time_limit=3600.0, node_limit=node_limit)
    return Macro(model, torch.device("cpu"), cfg)


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    torch.set_num_threads(1)
    tier, seed, spec, node_limit = job
    A, b, c = instance(tier, seed, 0)
    m = load_model(CKPT)
    s = make_solver(m, spec, node_limit)
    t0 = time.perf_counter()
    r = s.solve(A, b, c)
    d = r.diagnostics or {}
    it = s._iter_log
    log, seen = [], -1
    for t, n, ub, lb, op in d.get("trace", []):
        if n != seen:
            log.append([n, lb, ub, op, it[n - 1] if 0 < n <= len(it) else 0, t])
            seen = n
    return dict(tier=tier, seed=seed, spec=list(spec), sha=instance_hash(A, b, c), nodes=int(r.n_nodes),
                bound=d.get("global_lb"), obj=float(r.objective) if np.isfinite(r.objective) else None,
                wall=time.perf_counter() - t0, lp_iters=d.get("lp_iters_total"),
                spec_lp=d.get("spec_lp", 0), spec_iters=d.get("spec_iters", 0),
                spec_time=d.get("spec_time", 0.0), encode_time=float(s._timing.get("encode", 0.0)),
                log=log, exp=s._exp_log)


def all_specs():
    out = [("fixed", s) for s in FIXED]
    out += [("switch", s, c, h) for (c, h) in WINDOWS for s in SWITCH]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these spec strings")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line); done.add((r["seed"], tuple(r["spec"])))
    specs = all_specs()
    if a.only:
        specs = [s for s in specs if "_".join(map(str, s)) in a.only]
    # expensive runs first so the pool finishes evenly
    cost = lambda s: 3 if "P4" in s else (2 if s[0] == "fixed" and s[1] in ("P3", "P5a") else 1)
    jobs = sorted([(a.tier, sd, sp, a.node_limit) for sd in a.seeds for sp in specs
                   if (sd, tuple(sp)) not in done], key=lambda j: -cost(j[2]))
    print(f"{len(jobs)} jobs ({len(done)} done)", flush=True)
    with Pool(a.workers) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(_job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["seed"], r["spec"], r["nodes"], round(r["bound"], 4), round(r["wall"]), flush=True)


if __name__ == "__main__":
    main()
