"""
zerohalf_rounds.py — root gap closed by original-row zero-half cuts over
several separation rounds, measured with explicit LP re-solves.

Per instance (same generator / seeds as tools/run_benchmark.py):
  gomory        one round of the solver's root Gomory pool (all violated cuts)
  zh_heur       up to R rounds of separate_heuristic, K cuts per round
  zh_exact      up to R rounds of separate_exact (MIP reference), E cuts/round
  zh_heur+gom   Gomory pool first, then zero-half heuristic rounds
Each round adds the cuts permanently and re-solves the same LP; the bound
after every round is recorded. Gap closed is relative to a SCIP reference
(optimal when proven, else the best incumbent; recorded per instance).

    PYTHONPATH=. python tools/zerohalf_rounds.py --tier easy --seeds 0 2 3 \
        --n_instances 10 --out results/zerohalf/easy.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


class LP:
    def __init__(self, A, b, c):
        import highspy
        self.hs = highspy
        h = highspy.Highs()
        h.silent()
        n = A.shape[1]
        h.addVars(n, np.zeros(n), np.ones(n))
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, float))
        from scipy.sparse import csr_matrix
        S = csr_matrix(np.asarray(A, float))
        m = A.shape[0]
        h.addRows(m, np.asarray(b, float), np.full(m, highspy.kHighsInf), S.nnz,
                  S.indptr[:-1].astype(np.int32), S.indices.astype(np.int32), S.data)
        self.h = h

    def solve(self):
        self.h.run()
        if self.h.getModelStatus() != self.hs.HighsModelStatus.kOptimal:
            raise RuntimeError(f"LP status {self.h.getModelStatus()}")
        return (float(self.h.getInfo().objective_function_value),
                np.asarray(self.h.getSolution().col_value, float))

    def add(self, cuts):
        for lhs, rhs in cuts:
            nz = np.flatnonzero(np.abs(lhs) > 1e-12).astype(np.int32)
            self.h.addRow(float(rhs), self.hs.kHighsInf, len(nz), nz, lhs[nz].astype(float))


def gomory_round(A, b, c, lp, x):
    import highspy
    from bnb_wm.solver.gomory import generate_root_gomory_cuts
    pool = generate_root_gomory_cuts(A, b, c, highspy, max_cuts=200, time_limit=60.0)
    cuts = [(np.asarray(l, float), float(r)) for l, r in pool
            if float(r) - np.asarray(l, float) @ x > 1e-6]
    lp.add(cuts)
    return len(cuts)


def zh_rounds(A, lp, x, z, rounds, sep, trace, label):
    for r in range(rounds):
        t = time.perf_counter()
        cuts = sep(A, x)
        dt = time.perf_counter() - t
        if not cuts:
            trace.append({"config": label, "round": r + 1, "bound": z, "n_cuts": 0, "sep_time": dt})
            break
        lp.add([(lhs, rhs) for lhs, rhs, _, _ in cuts])
        z_new, x = lp.solve()
        trace.append({"config": label, "round": r + 1, "bound": z_new, "n_cuts": len(cuts),
                      "sep_time": dt, "max_viol": float(cuts[0][3]),
                      "mean_rows": float(np.mean([len(c[2]) for c in cuts]))})
        if z_new < z + 1e-7:
            z = z_new
            break
        z = z_new
    return z


def run(job):
    from tools.run_benchmark import instance
    from tools.cut_opportunity import scip_reference
    from bnb_wm.solver.zerohalf import separate_fast as separate_heuristic, separate_exact
    tier, seed, idx, rounds, k_heur, e_exact, exact_tl, ref_tl, skip_exact = job
    A, b, c = instance(tier, seed, idx)
    rec = {"tier": tier, "seed": seed, "idx": idx, "trace": []}
    rec["ref_obj"], rec["ref_optimal"] = scip_reference(A, b, c, ref_tl)

    lp = LP(A, b, c)
    z0, x0 = lp.solve()
    rec["root_lp"] = z0

    lp = LP(A, b, c); lp.solve()
    t = time.perf_counter(); ng = gomory_round(A, b, c, lp, x0)
    zg, xg = lp.solve()
    rec["final"] = {"gomory": zg}
    rec["trace"].append({"config": "gomory", "round": 1, "bound": zg, "n_cuts": ng,
                         "sep_time": time.perf_counter() - t})

    heur = lambda A_, x_: separate_heuristic(A_, x_, max_cuts=k_heur)
    lp = LP(A, b, c); z, x = lp.solve()
    rec["final"]["zh_heur"] = zh_rounds(A, lp, x, z, rounds, heur, rec["trace"], "zh_heur")

    lp = LP(A, b, c); lp.solve(); gomory_round(A, b, c, lp, x0); z, x = lp.solve()
    rec["final"]["zh_heur+gom"] = zh_rounds(A, lp, x, z, rounds, heur, rec["trace"], "zh_heur+gom")

    if not skip_exact:
        exact = lambda A_, x_: separate_exact(A_, x_, time_limit=exact_tl, n_cuts=e_exact)
        lp = LP(A, b, c); z, x = lp.solve()
        rec["final"]["zh_exact"] = zh_rounds(A, lp, x, z, rounds, exact, rec["trace"], "zh_exact")

    gap = rec["ref_obj"] - z0 if rec["ref_obj"] is not None else None
    rec["gap_closed"] = ({k: (v - z0) / gap for k, v in rec["final"].items()}
                         if gap and gap > 1e-9 else None)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--k_heur", type=int, default=20)
    ap.add_argument("--e_exact", type=int, default=5)
    ap.add_argument("--exact_time", type=float, default=10.0)
    ap.add_argument("--ref_time", type=float, default=60.0)
    ap.add_argument("--skip_exact", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, s, i, a.rounds, a.k_heur, a.e_exact, a.exact_time, a.ref_time, a.skip_exact)
            for s in a.seeds for i in range(a.n_instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    ok = [r for r in recs if r["gap_closed"]]
    lines = [f"{a.tier}: {len(recs)} instances, reference optimal on "
             f"{sum(bool(r['ref_optimal']) for r in recs)}; rounds<= {a.rounds}",
             f"{'config':14s} {'gap closed mean':>16s} {'median':>8s} {'min':>7s} {'max':>7s} {'sep s/inst':>11s} {'cuts/inst':>10s}"]
    for cfg in ["gomory", "zh_heur", "zh_heur+gom", "zh_exact"]:
        g = [r["gap_closed"][cfg] for r in ok if cfg in r["gap_closed"]]
        if not g:
            continue
        st = [sum(t["sep_time"] for t in r["trace"] if t["config"] == cfg) for r in ok]
        nc = [sum(t["n_cuts"] for t in r["trace"] if t["config"] == cfg) for r in ok]
        lines.append(f"{cfg:14s} {100*np.mean(g):15.2f}% {100*np.median(g):7.2f}% "
                     f"{100*np.min(g):6.2f}% {100*np.max(g):6.2f}% {np.mean(st):11.2f} {np.mean(nc):10.1f}")
    s = "\n".join(lines)
    out.with_suffix(".md").write_text(f"```\n{s}\n```\n")
    print(s)


if __name__ == "__main__":
    main()
