"""
P2/P3 — controlled revalidation: PC-0, hybrid d<=6, A-3 and SCIP default.
Pre-registration: results/latent_corr/revalidation_preregistration.md.

Arms (one harness; same instance, same controls):
  pc0    PC-0 pseudocost at every depth (hybrid fallback with neural depth -1; no encoder call)
  hyb6   v3 policy on fresh encodings at depth <= 6, PC-0 below (deployed hybrid)
  A3     v3 at depth <= 3, fixed-anchor direct scorer below (Stage 2 selection)
  scip   SCIP default (presolve, cuts, heuristics), single thread
Controlled: one process at a time (fresh spawn process per run), every numerical
library, HiGHS and SCIP at 1 thread, arm order shuffled per instance, identical
warm-up (10-node solve of 750050 with the same arm), 300 s, 50,000-node cap.
Log rows for every arm: [nodes, lb, ub, open, lp_iters, t].

python tools/revalidate_controlled.py --seeds 750084 ... 750093 --out results/latent_corr/revalidation_medium.jsonl
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("BNB_THREADS", "1")

import argparse, json, random, time
from multiprocessing import get_context
from pathlib import Path

ARMS = {"pc0": ("hyb", -1), "hyb6": ("hyb", 6), "A3": ("A", 3), "scip": ("scip", None)}
DEFAULT_ARMS = list(ARMS)
# Primal-diving arms (root LP4 + one randomised LP dive every DIVE_EVERY nodes,
# capped at DIVE_FRAC of elapsed time; every dive cover independently checked).
DIVE = dict(root_dive="lp4", dive_every=200, dive_time_frac=0.10)
ARMS.update({"pc0dive": ("hyb", -1, DIVE), "A3dive": ("A", 3, DIVE)})
# Stage 1 (results/latent_corr/stage1_preregistration.md): at every deep A-3
# node (depth > 3, >= 2 fractional), rerank A-3's top-k by exact product SB, or
# pick uniformly within the top-k (perturbation control). Probe LPs run on a
# separate HiGHS instance and are counted apart from ordinary tree LPs.
ARMS.update({f"A3{m}{k}": ("A", 3, dict(shallow_rerank=mode, rerank_k=k))
             for m, mode in (("sb", "sb"), ("r", "rand_top5")) for k in (3, 5)})
# Stage 2C (results/latent_corr/stage2c_preregistration.md): scoring rules over
# A-3's top-3 with Stage 2 gain definitions (tools/latent_prop_solver._stage2c_rerank).
ARMS.update({f"C2{n}": ("A", 3, dict(shallow_rerank=f"c2_{m}", rerank_k=3))
             for n, m in (("SB3", "sb"), ("SUM3", "sum"), ("OFF3", "off"), ("ADD3", "add"), ("EX2", "ex2"))})
# Stage 3E Step 2 (docs/research/stage3a-plan.md §20): frozen learned predictors over A-3's top-3
# with a frozen override threshold (tools/stage3e_policy.py).
ARMS.update({"S3E_C": ("A", 3, dict(shallow_rerank="s3e_C", rerank_k=3)),
             "S3E_G": ("A", 3, dict(shallow_rerank="s3e_G", rerank_k=3))})
# DP solver confirmation (docs/research/dp-confirmation.md): frozen Stage 5 DP + τ over A-3's top-3
ARMS["DPfast"] = ("A", 3, dict(shallow_rerank="dp", rerank_k=3, dp_backend="native"))
ARMS["DPcheck"] = ("A", 3, dict(shallow_rerank="dp", rerank_k=3, dp_backend="verify"))
ARMS.update({"DP": ("A", 3, dict(shallow_rerank="dp", rerank_k=3))})
CODE = {"hyb": "P0", "A": "P2"}
WARM_SEED = 750050


def _scip(A, b, c, node_limit, time_limit):
    import numpy as np
    from pyscipopt import Model, Eventhdlr, SCIP_EVENTTYPE
    m_rows, n_cols = A.shape
    m = Model()
    m.hideOutput(True)
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/nodes", int(node_limit))
    m.setParam("parallel/maxnthreads", 1)
    m.setParam("lp/threads", 1)
    xs = [m.addVar(f"x{j}", vtype="B", obj=float(c[j])) for j in range(n_cols)]
    for i in range(m_rows):
        nz = np.flatnonzero(A[i] > 0)
        m.addCons(sum(xs[j] for j in nz) >= float(b[i]))
    m.setMinimize()
    log, t0 = [], [None]

    class _Ev(Eventhdlr):
        def eventinit(self):
            self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED | SCIP_EVENTTYPE.BESTSOLFOUND, self)

        def eventexit(self):
            self.model.dropEvent(SCIP_EVENTTYPE.NODESOLVED | SCIP_EVENTTYPE.BESTSOLFOUND, self)

        def eventexec(self, event):
            mm = self.model
            ub = float(mm.getSolObjVal(mm.getBestSol())) if mm.getNSols() > 0 else None
            try:
                lb = float(mm.getDualbound())
            except Exception:
                lb = None
            op = None
            if event.getType() == SCIP_EVENTTYPE.NODESOLVED:   # tree queries are invalid in presolve
                op = int(mm.getNLeaves() + mm.getNChildren() + mm.getNSiblings())
            log.append([int(mm.getNNodes()), lb, ub, op, int(mm.getNLPIterations()),
                        round(time.perf_counter() - t0[0], 4)])

    m.includeEventhdlr(_Ev(), "cutworld_trace", "bound / incumbent trace")
    t0[0] = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t0[0]
    obj = float(m.getObjVal()) if m.getNSols() > 0 else None
    bound = float(m.getDualbound())
    st = m.getStatus()
    if obj is not None:   # final row (event order can leave the last state unlogged)
        log.append([int(m.getNNodes()), bound, obj, None, int(m.getNLPIterations()), round(wall, 4)])
    return dict(nodes=int(m.getNNodes()), bound=bound, obj=obj, wall=wall,
                status="optimal" if st == "optimal" else ("timeout" if st in ("timelimit", "nodelimit") else st),
                scip_status=st, log=log, lp_iters=int(m.getNLPIterations()),
                scip_version=str(m.version()) if hasattr(m, "version") else None)


def _run(job):
    import resource
    from bnb_wm.threads import torch_threads, runtime_info, check
    torch_threads(1)
    from tools.run_benchmark import instance, instance_hash
    tier, seed, arm, nl, tl = job
    kind, d = ARMS[arm][:2]
    extra = ARMS[arm][2] if len(ARMS[arm]) > 2 else {}
    Aw, bw, cw = instance(tier, WARM_SEED, 0)
    A, b, c = instance(tier, seed, 0)
    if kind == "scip":
        _scip(Aw, bw, cw, 10, 60)                                            # warm-up, discarded
        la0 = os.getloadavg()[0]
        t0, c0 = time.perf_counter(), time.process_time()
        r = _scip(A, b, c, nl, tl)
        r.update(cpu=time.process_time() - c0, encoder_calls=0, sha=instance_hash(A, b, c),
                 peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    else:
        from tools.latent_prop_solver import _job, make_solver, CKPT
        from tools.real_child_check import load_model
        opts = {"anchor": d, **extra}
        make_solver(load_model(CKPT), CODE[kind], 10, 60, **opts).solve(Aw, bw, cw)   # warm-up, discarded
        la0 = os.getloadavg()[0]
        r = _job((tier, seed, CODE[kind], nl, tl, opts))
        # convert the solver log [n, lb, ub, open, iters, t] — already in this format
    ti = runtime_info()
    r.update(tier=tier, seed=seed, arm=arm, load1_before=la0, load1_after=os.getloadavg()[0],
             threads=ti, thread_violations=check(ti),
             basis_mode=None if kind == "scip" else os.environ.get("BNB_BASIS_MODE", "parent"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--node_limit", type=int, default=50000)
    ap.add_argument("--time_limit", type=float, default=300.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["arm"]) for r in map(json.loads, open(out))} if out.exists() else set()
    ctx = get_context("spawn")
    for s in a.seeds:
        order = [x for x in ARMS if x in a.arms]; random.Random(s).shuffle(order)
        for pos, arm in enumerate(order):
            if (s, arm) in done:
                continue
            with ctx.Pool(1) as pool:
                r = pool.apply(_run, ((a.tier, s, arm, a.node_limit, a.time_limit),))
            r["order_pos"] = pos
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(s, arm, pos, r["nodes"], round(r["wall"]), round(r["bound"] or 0, 3), r["obj"],
                  f"load={r['load1_before']:.2f}", f"viol={r['thread_violations']}", flush=True)


if __name__ == "__main__":
    main()
