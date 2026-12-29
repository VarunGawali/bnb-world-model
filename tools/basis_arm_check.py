"""
Legacy vs parent warm start: are the search trajectories of every arm unchanged?
For each arm, runs the solver to --node_limit nodes in both basis modes and
compares the full node-LP sequence (hash of each LP's bounds, in order), nodes,
bound, incumbent, LP iterations and LP time.

python tools/basis_arm_check.py --seeds 750115 --out results/latent_corr/basis_arm_check.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit
if __name__ == "__main__":
    _threads_limit()
import argparse, hashlib, json, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

# (label, solver arm code, anchor)
ARMS = [("pc0", "P0", -1), ("hyb6", "P0", 6), ("A3", "P2", 3), ("B3", "P3", 3),
        ("C3", "P4", 3), ("D3", "P5", 3), ("R3", "P6", 3)]


def _job(args):
    seed, node_limit = args
    from bnb_wm.threads import torch_threads, runtime_info, check as tcheck
    torch_threads(1)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT, make_solver
    from tools.run_benchmark import instance, instance_hash
    A, b, c = instance("medium", seed, 0)
    model = load_model(CKPT)
    out = dict(seed=seed, sha=instance_hash(A, b, c), node_limit=node_limit, arms={})
    for lab, code, anchor in ARMS:
        res = {}
        for mode in ("legacy", "parent"):
            _os.environ["BNB_BASIS_MODE"] = mode
            base = make_solver(model, code, node_limit, 1e6, anchor=anchor)

            class Rec(type(base)):
                def _lp_init(self):
                    super()._lp_init()
                    self._h = []

                def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
                    self._h.append(hashlib.md5(np.concatenate([vlb, vub]).tobytes()).hexdigest()[:12])
                    return super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)

            s = Rec(model, base.device, base.cfg)
            t0 = time.perf_counter(); r = s.solve(A, b, c); wall = time.perf_counter() - t0
            d = r.diagnostics or {}
            res[mode] = dict(nodes=int(r.n_nodes), bound=d.get("global_lb"),
                             obj=float(r.objective) if np.isfinite(r.objective) else None, wall=wall,
                             lp_iters=int(s._lp.lp_iters), lp_time=float(s._lp.lp_time),
                             basis_counts=dict(s._lp.basis_counts), seq=s._h)
        L, P = res["legacy"], res["parent"]
        first = next((i for i, (x, y) in enumerate(zip(L["seq"], P["seq"])) if x != y), None)
        same = first is None and len(L["seq"]) == len(P["seq"])
        for m in res.values():
            m.pop("seq")
        out["arms"][lab] = dict(legacy=L, parent=P, seq_identical=same, first_divergence=first)
        print(seed, lab, "identical" if same else f"diverges at LP {first}", L["lp_iters"], P["lp_iters"], flush=True)
    _os.environ["BNB_BASIS_MODE"] = "parent"
    ti = runtime_info()
    out.update(threads=ti, thread_violations=tcheck(ti))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in open(out)} if out.exists() else set()
    ctx = get_context("spawn")
    for s in a.seeds:
        if s in done:
            continue
        with ctx.Pool(1) as pool:
            r = pool.apply(_job, ((s, a.node_limit),))
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
