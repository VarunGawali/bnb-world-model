"""
zerohalf_e2e.py — end-to-end effect of zero-half cuts on branch-and-bound.

Same classical harness for every row (most-fractional branching, best-bound
node selection, periodic primal heuristic); only the cut mode differs:
  none, gomory (root Gomory pool, max violation, nodes up to depth --depth),
  zh_root (zero-half rounds at the root only), zh_tree (root rounds + one
  round per node up to depth --depth, total cut budget --budget).

Records status, objective, nodes, wall time, LP time, cuts, separation time
and proven gap; every returned solution is checked independently.

    PYTHONPATH=. python tools/zerohalf_e2e.py --tier easy --seeds 0 2 3 \
        --n_instances 10 --time_limit 300 --out results/zerohalf_e2e/easy.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODES = {"none": "none", "gomory": "heuristic", "zh_root": "zerohalf_root", "zh_tree": "zerohalf"}


def run(job):
    from tools.run_benchmark import instance
    from bnb_wm.solver.classical_bnb import ClassicalBnBSolver
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.lp_backend import incumbent_check
    tier, seed, idx, row, tl, depth, budget = job
    A, b, c = instance(tier, seed, idx)
    cfg = SolverConfig(branch_mode="most_fractional", cut_mode=MODES[row],
                       node_selection="bound", time_limit=tl, node_limit=10 ** 7,
                       cut_budget_cap=budget, cut_depth_max=depth, cut_rounds=1,
                       ors_cascade=False, katz_weight=0.0, primal_heuristic=True,
                       primal_heuristic_every=50, trace_every=0)
    s = ClassicalBnBSolver(cfg, sb_init=0, eta=99)
    t = time.perf_counter()
    r = s.solve(A, b, c)
    wall = time.perf_counter() - t
    chk = incumbent_check(A, b, r.solution)
    d = r.diagnostics or {}
    return {"tier": tier, "seed": seed, "idx": idx, "row": row, "status": r.status,
            "obj": None if r.solution is None else float(r.objective),
            "nodes": int(r.n_nodes), "wall": wall, "lp_time": float(r.lp_time),
            "cuts": int(r.cuts_added), "gap": float(r.optimality_gap),
            "zh_sep_time": float(d.get("zh_sep_time", 0.0)),
            "zh_rounds": int(d.get("zh_rounds", 0)),
            "feasible": bool(chk.get("incumbent_feasible", False))}


def sgm(v, shift):
    v = np.asarray(v, float)
    return float(np.exp(np.mean(np.log(v + shift))) - shift)


def summarize(recs, tl):
    from scipy.stats import wilcoxon
    by = {}
    for r in recs:
        by.setdefault(r["row"], {})[(r["seed"], r["idx"])] = r
    keys = sorted(set.intersection(*[set(v) for v in by.values()]))
    lines = [f"{len(keys)} instances, time limit {tl}s",
             f"{'row':9s} {'solved':>7s} {'SGM nodes':>10s} {'SGM time':>9s} {'mean gap':>9s} "
             f"{'cuts':>6s} {'sep s':>6s} {'p nodes vs none':>16s} {'p time vs none':>15s}"]
    for row in MODES:
        if row not in by:
            continue
        rs = [by[row][k] for k in keys]
        base = [by["none"][k] for k in keys]
        solved = np.mean([x["status"] == "optimal" for x in rs])
        pn = pt = float("nan")
        if row != "none":
            dn = [a["nodes"] - b_["nodes"] for a, b_ in zip(rs, base)]
            dt = [a["wall"] - b_["wall"] for a, b_ in zip(rs, base)]
            if any(dn):
                pn = wilcoxon(dn).pvalue
            if any(dt):
                pt = wilcoxon(dt).pvalue
        lines.append(f"{row:9s} {100*solved:6.0f}% {sgm([x['nodes'] for x in rs], 10):10.0f} "
                     f"{sgm([x['wall'] for x in rs], 1):9.1f} {100*np.mean([x['gap'] for x in rs if np.isfinite(x['gap'])]):8.2f}% "
                     f"{np.mean([x['cuts'] for x in rs]):6.0f} {np.mean([x['zh_sep_time'] for x in rs]):6.2f} "
                     f"{pn:16.3g} {pt:15.3g}")
    bad = [r for r in recs if r["obj"] is not None and not r["feasible"]]
    lines.append(f"infeasible incumbents: {len(bad)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=10)
    ap.add_argument("--rows", nargs="+", default=list(MODES))
    ap.add_argument("--time_limit", type=float, default=300.0)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, s, i, row, a.time_limit, a.depth, a.budget)
            for s in a.seeds for i in range(a.n_instances) for row in a.rows]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    s = summarize(recs, a.time_limit)
    out.with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


if __name__ == "__main__":
    main()
