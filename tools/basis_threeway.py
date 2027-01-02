"""
Three-way warm-start diagnostic (after the setBasis fix, 2026-12-29).

Modes of LPBackend (env BNB_BASIS_MODE / basis_mode):
  cold    clearSolver() before every LP
  legacy  ignore the parent basis; start from the previously solved node's state
          (= every result before 2026-12-29)
  parent  install the parent's optimal basis with setBasis(HighsBasis)

Part A, trajectory level: A-3 (anchor 3) to --node_limit nodes in each mode
(nodes, bound, LP iterations, LP time, wall, basis install counts).

Part B, replay: the node-LP sequence of the parent and the legacy trajectory
(bounds + parent basis, in processing order) is re-solved by
  P  persistent backend, parent mode (reproduces a parent-mode trajectory)
  L  persistent backend, legacy mode (reproduces a legacy-mode trajectory)
  C  cold
  Q  isolated probe: cleared instance + parent basis (what the screen's probes do)
and compared per LP: objective agreement, iterations, seconds, fractional-set overlap,
and probe (Q) vs real (P on the parent sequence, L on the legacy sequence) work.

python tools/basis_threeway.py --seeds 750110 750111 750112 750113 750114 \
    --out results/latent_corr/basis_threeway.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit
if __name__ == "__main__":
    _threads_limit()
import argparse, json, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MODES = ("cold", "legacy", "parent")


def _recording_solver(model, node_limit):
    from tools.latent_prop_solver import make_solver
    base = make_solver(model, "P2", node_limit, 1e6, anchor=3)

    class Rec(type(base)):
        def _lp_init(self):
            super()._lp_init()
            self._seq = []

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            self._seq.append((vlb.copy(), vub.copy(),
                              None if warm_basis is None else ([int(s) for s in warm_basis[0]],
                                                               [int(s) for s in warm_basis[1]])))
            return super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)

    return Rec(model, base.device, base.cfg)


def _frac(x):
    return frozenset(np.flatnonzero((x > 1e-6) & (x < 1 - 1e-6)).tolist())


def _replay(A, b, c, seq):
    import highspy
    from bnb_wm.solver.lp_backend import LPBackend
    be = {"P": LPBackend(highspy, A, b, c, basis_mode="parent"),
          "L": LPBackend(highspy, A, b, c, basis_mode="legacy"),
          "C": LPBackend(highspy, A, b, c, basis_mode="cold"),
          "Q": LPBackend(highspy, A, b, c, basis_mode="parent")}
    out = {k: dict(st=[], obj=[], it=[], s=[]) for k in be}
    fr = {k: [] for k in be}
    for vlb, vub, basis in seq:
        for k, lp in be.items():
            if k == "Q":
                lp._model.clearSolver()
            i0, t0 = lp.lp_iters, time.perf_counter()
            r = lp.solve(vlb, vub, basis)
            out[k]["s"].append(time.perf_counter() - t0)
            out[k]["it"].append(lp.lp_iters - i0)
            out[k]["st"].append(r.status if not r.feasible else "optimal")
            out[k]["obj"].append(float(r.obj) if r.feasible else None)
            fr[k].append(_frac(r.x) if r.feasible else None)
    jac = {}
    for k in ("L", "C", "Q"):
        v = [len(a & b_) / max(len(a | b_), 1) for a, b_ in zip(fr["P"], fr[k]) if a is not None and b_ is not None]
        same = [a == b_ for a, b_ in zip(fr["P"], fr[k]) if a is not None and b_ is not None]
        jac[k] = dict(mean_jaccard=float(np.mean(v)) if v else None, identical=float(np.mean(same)) if same else None)
    counts = {k: lp.basis_counts for k, lp in be.items()}
    return dict(lp=out, frac_vs_P=jac, basis_counts=counts)


def _job(args):
    seed, node_limit = args
    from bnb_wm.threads import torch_threads, runtime_info, check as tcheck
    torch_threads(1)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT
    from tools.run_benchmark import instance, instance_hash
    A, b, c = instance("medium", seed, 0)
    model = load_model(CKPT)
    res = dict(seed=seed, sha=instance_hash(A, b, c), node_limit=node_limit, traj={}, replay={})
    seqs = {}
    for mode in MODES:
        _os.environ["BNB_BASIS_MODE"] = mode
        s = _recording_solver(model, node_limit)
        t0 = time.perf_counter(); r = s.solve(A, b, c); wall = time.perf_counter() - t0
        d = r.diagnostics or {}
        res["traj"][mode] = dict(nodes=int(r.n_nodes), bound=d.get("global_lb"),
                                 obj=float(r.objective) if np.isfinite(r.objective) else None,
                                 status=r.status, wall=wall, lp_iters=int(s._lp.lp_iters),
                                 lp_time=float(s._lp.lp_time), n_lp=len(s._seq),
                                 basis_counts=dict(s._lp.basis_counts))
        if mode in ("parent", "legacy"):
            seqs[mode] = s._seq
    _os.environ["BNB_BASIS_MODE"] = "parent"
    for mode, seq in seqs.items():
        res["replay"][mode] = _replay(A, b, c, seq)
    ti = runtime_info()
    res.update(threads=ti, thread_violations=tcheck(ti), load1=_os.getloadavg()[0])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=1000)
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
        t = r["traj"]
        print(s, {m: (t[m]["nodes"], round(t[m]["bound"] or 0, 3), t[m]["lp_iters"], round(t[m]["lp_time"], 1))
                  for m in MODES}, f"viol={r['thread_violations']}", flush=True)


if __name__ == "__main__":
    main()
