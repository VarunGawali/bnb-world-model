"""
cut_headroom_scip.py — how much of the root gap can cutting planes close at all?

Runs SCIP's root cut loop on the benchmark instances (same generator/seeds as
tools/run_benchmark.py) with presolve, heuristics and restarts off, so the
formulation stays the plain Set Cover LP. For each configuration it records the
root dual bound after separation and reports the share of the root gap closed,
relative to a reference objective (SCIP optimum or best incumbent).

Configurations: no cuts (root LP), all default separators, and each separator
family alone (root only, unlimited rounds within SCIP's defaults).

    PYTHONPATH=. python tools/cut_headroom_scip.py --tier easy --seeds 0 2 3 \
        --n_instances 10 --out results/cut_headroom/easy.json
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

# Separator groups. In SCIP the gomory separator also emits GMI / strong CG
# cuts (gomorymi / strongcg are its child separators); aggregation drives
# cmir, flowcover and knapsack-cover cuts.
FAMILIES = {
    "gomory": ["gomory", "gomorymi", "strongcg"],
    "zerohalf": ["zerohalf"],
    "aggregation": ["aggregation", "cmir", "flowcover", "knapsackcover"],
    "clique": ["clique"],
    "oddcycle": ["oddcycle"],
}
MODES = ["all", "all_aggressive"] + list(FAMILIES)


def build(A, b, c):
    import pyscipopt
    m = pyscipopt.Model()
    m.hideOutput(True)
    x = [m.addVar(vtype="B", obj=float(c[j])) for j in range(A.shape[1])]
    for i in range(A.shape[0]):
        nz = np.flatnonzero(A[i])
        m.addCons(pyscipopt.quicksum(x[j] for j in nz) >= float(b[i]))
    return m


def root_bound(A, b, c, mode, time_limit):
    import pyscipopt
    from pyscipopt import SCIP_PARAMSETTING
    m = build(A, b, c)
    m.setParam("parallel/maxnthreads", 1)
    m.setPresolve(SCIP_PARAMSETTING.OFF)
    m.setHeuristics(SCIP_PARAMSETTING.OFF)
    m.setParam("presolving/maxrestarts", 0)
    m.setParam("limits/nodes", 1)
    m.setParam("limits/time", float(time_limit))
    m.setParam("propagating/maxroundsroot", 0)
    if mode == "none":
        m.setSeparating(SCIP_PARAMSETTING.OFF)
    elif mode == "all_aggressive":
        m.setSeparating(SCIP_PARAMSETTING.AGGRESSIVE)
    elif mode in FAMILIES:
        names = {k.split("/")[1] for k in m.getParams()
                 if k.startswith("separating/") and k.count("/") == 2}
        for n in names:                      # switch every separator off ...
            try:
                m.setParam(f"separating/{n}/freq", -1)
            except Exception:
                pass
        for n in FAMILIES[mode]:             # ... then the group on, root only
            m.setParam(f"separating/{n}/freq", 0)
            try:
                m.setParam(f"separating/{n}/maxroundsroot", -1)
            except Exception:
                pass
        m.setParam("separating/maxroundsroot", -1)
    t = time.perf_counter()
    m.optimize()
    return float(m.getDualbound()), time.perf_counter() - t, m.getNCuts(), m.getNCutsApplied()


def reference(A, b, c, time_limit):
    m = build(A, b, c)
    m.setParam("parallel/maxnthreads", 1)
    m.setParam("limits/time", float(time_limit))
    m.optimize()
    return float(m.getObjVal()), m.getStatus() == "optimal"


def run(job):
    from tools.run_benchmark import instance
    tier, seed, idx, ref_tl, root_tl = job
    A, b, c = instance(tier, seed, idx)
    rec = {"tier": tier, "seed": seed, "idx": idx}
    rec["ref_obj"], rec["ref_optimal"] = reference(A, b, c, ref_tl)
    z0, t0, _, _ = root_bound(A, b, c, "none", root_tl)
    rec["root_lp"] = z0
    gap = rec["ref_obj"] - z0
    rec["configs"] = {}
    for mode in MODES:
        try:
            z, t, nc, na = root_bound(A, b, c, mode, root_tl)
            rec["configs"][mode] = {"bound": z, "time": t, "cuts_found": nc,
                                    "cuts_applied": na,
                                    "gap_closed": (z - z0) / gap if gap > 1e-9 else None}
        except Exception as e:                       # unknown parameter etc.
            rec["configs"][mode] = {"error": str(e)}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=10)
    ap.add_argument("--ref_time", type=float, default=60.0)
    ap.add_argument("--root_time", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, s, i, a.ref_time, a.root_time) for s in a.seeds for i in range(a.n_instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    lines = [f"{a.tier}: {len(recs)} instances, reference optimal on "
             f"{sum(r['ref_optimal'] for r in recs)}",
             f"{'config':22s} {'gap closed mean':>16s} {'median':>8s} {'cuts applied':>13s} {'time s':>7s}"]
    for mode in MODES:
        g = [r["configs"][mode].get("gap_closed") for r in recs]
        g = [v for v in g if v is not None]
        na = [r["configs"][mode].get("cuts_applied", 0) for r in recs]
        tt = [r["configs"][mode].get("time", 0) for r in recs]
        if g:
            lines.append(f"{mode:22s} {100*np.mean(g):15.2f}% {100*np.median(g):7.2f}% "
                         f"{np.mean(na):13.1f} {np.mean(tt):7.2f}")
        else:
            lines.append(f"{mode:22s} {'n/a':>16s}")
    s = "\n".join(lines)
    out.with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


if __name__ == "__main__":
    main()
