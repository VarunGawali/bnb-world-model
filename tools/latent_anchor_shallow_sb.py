"""
Shallow decision-quality probes for the anchor-depth ablation (CPU test 6).

Phase A probed only depth >= 7. This replays the same full-v3 dev trajectories
(750051-750060, 1,000 nodes, identical to the latent_corr npz trajectories) and
adds exact product strong branching at EVERY processed node of depth 1-6
(gains capped at incumbent - parent bound, isolated speculative LPs), plus the
solver's own PC-0 choice. The trajectory is not changed.

python tools/latent_anchor_shallow_sb.py --out results/latent_corr/shallow_sb_dev.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit
if __name__ == "__main__":
    _threads_limit()
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

CKPT = "checkpoints/v3/joint/phase4_best.pt"
MAX_DEPTH = 6


def make_solver(model, node_limit):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    from tools.latent_prop_offline import make_solver as _pa
    Diag = type(_pa(model, 1, 1, 0))          # reuse Phase A's _sb (product SB, capped gains)

    class Shallow(Diag.__mro__[1]):           # Phase A Diag without its deep-node diagnostics
        def _lp_init(self):
            super()._lp_init(); self._rows = []

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            bv, toks = NeuralBnBSolver._select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob)
            if 1 <= node.depth <= MAX_DEPTH:
                F = np.asarray(frac_idx, dtype=np.int64)
                pc = int(F[int(np.argmax(self._pc.scores(F, x)))])
                sb = self._sb(node, F, getattr(self, "_cur_ub", np.inf))
                self._rows.append(dict(node=int(node.node_id), depth=int(node.depth), nF=int(len(F)),
                                       fresh=int(bv), pc0=pc, sb=sb))
            return bv, toks

        def _push_children(self, heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id):
            self._cur_ub = global_ub
            return super()._push_children(heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id)

    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=10 ** 6, cut_mode="none",
                       size_weight=0.0, ctg_weight=0.0, time_limit=7200.0, node_limit=node_limit)
    return Shallow(model, torch.device("cpu"), cfg)


def _job(seed):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    torch.set_num_threads(1)
    A, b, c = instance("medium", seed, 0)
    s = make_solver(load_model(CKPT), 1000)
    t0 = time.perf_counter(); r = s.solve(A, b, c)
    return dict(seed=seed, sha=instance_hash(A, b, c), nodes=int(r.n_nodes), wall=time.perf_counter() - t0, rows=s._rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(750051, 750061)))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in open(out)} if out.exists() else set()
    with Pool(a.workers, maxtasksperchild=1) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(_job, [s for s in a.seeds if s not in done]):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["seed"], len(r["rows"]), f"{r['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
