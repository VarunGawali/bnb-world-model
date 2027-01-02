"""
cut_opportunity.py — how much is there to gain from choosing root Gomory cuts?

For each instance (same generator and seeds as tools/run_benchmark.py) this
builds the solver's root Gomory pool (bnb_wm.solver.gomory, the path the
corrected NeuralBnBSolver uses), keeps the cuts violated by the root LP point,
and measures from the same root LP:

  single-cut gains   bound gain of adding each violated cut alone
                     -> pool opportunity  (best single cut vs. no cut)
                     -> selection regret  (best vs. random / raw violation /
                                           efficacy = violation / ||lhs||)
  batch gains (k)    top-k by violation, top-k by efficacy, random k (mean of
                     several draws), greedy sequential (re-measure marginal
                     gain after each pick; an expensive reference), whole pool
  costs              LP re-solve time with the cuts, generator time

Gains are also reported as a share of the root gap, using a SCIP reference
(optimal when proven, otherwise the best incumbent within the reference
budget; recorded per instance).

The attention rule needs the trained checkpoint and is not measured here.
No neural model is used; this runs on CPU.

    PYTHONPATH=. python tools/cut_opportunity.py --tier easy --seeds 0 --n_instances 10 \
        --out results/cut_opportunity/easy.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ LP helper
class RootLP:
    """Root LP relaxation of min cx, Ax >= b, 0 <= x <= 1, with temporary cut rows."""

    def __init__(self, A, b, c):
        import highspy
        self.hs = highspy
        h = highspy.Highs()
        h.silent()
        n = A.shape[1]
        self.n, self.m = n, A.shape[0]
        h.addVars(n, np.zeros(n), np.ones(n))
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, float))
        inf = highspy.kHighsInf
        for i in range(self.m):
            nz = np.flatnonzero(A[i]).astype(np.int32)
            h.addRow(float(b[i]), inf, len(nz), nz, A[i, nz].astype(float))
        self.h = h

    def solve(self):
        t = time.perf_counter()
        self.h.run()
        dt = time.perf_counter() - t
        st = self.h.getModelStatus()
        if st != self.hs.HighsModelStatus.kOptimal:
            return None, None, dt, str(st)
        obj = float(self.h.getInfo().objective_function_value)
        x = np.asarray(self.h.getSolution().col_value, float)
        return obj, x, dt, "optimal"

    def with_cuts(self, cuts):
        """Objective with the given cuts added; rows are removed afterwards."""
        inf = self.hs.kHighsInf
        base = self.h.getNumRow()
        for lhs, rhs in cuts:
            nz = np.flatnonzero(np.abs(lhs) > 1e-12).astype(np.int32)
            self.h.addRow(float(rhs), inf, len(nz), nz, lhs[nz].astype(float))
        obj, _, dt, st = self.solve()
        k = self.h.getNumRow() - base
        if k:
            self.h.deleteRows(k, np.arange(base, base + k, dtype=np.int32))
        return obj, dt, st


def scip_reference(A, b, c, time_limit):
    import pyscipopt
    m = pyscipopt.Model()
    m.hideOutput(True)
    m.setParam("limits/time", float(time_limit))
    m.setParam("parallel/maxnthreads", 1)
    x = [m.addVar(vtype="B", obj=float(c[j])) for j in range(A.shape[1])]
    for i in range(A.shape[0]):
        nz = np.flatnonzero(A[i])
        m.addCons(pyscipopt.quicksum(x[j] for j in nz) >= float(b[i]))
    m.optimize()
    if m.getNSols() == 0:
        return None, False
    return float(m.getObjVal()), m.getStatus() == "optimal"


# ------------------------------------------------------------------ one instance
def run_instance(job):
    import highspy
    from tools.run_benchmark import instance
    from bnb_wm.solver.gomory import generate_root_gomory_cuts

    tier, seed, idx, k, n_random, greedy_cap, ref_tl = job
    A, b, c = instance(tier, seed, idx)
    rec = {"tier": tier, "seed": seed, "idx": idx}
    rng = np.random.default_rng(1000 * seed + idx)

    lp = RootLP(A, b, c)
    z0, x0, t0, st = lp.solve()
    rec["root_status"], rec["root_obj"], rec["root_lp_time"] = st, z0, t0
    if z0 is None:
        return rec

    t = time.perf_counter()
    pool = generate_root_gomory_cuts(A, b, c, highspy, max_cuts=200, time_limit=60.0)
    rec["gen_time"] = time.perf_counter() - t
    rec["pool_size"] = len(pool)
    cuts = [(np.asarray(l, float), float(r)) for l, r in pool]
    viol = np.array([r - l @ x0 for l, r in cuts]) if cuts else np.zeros(0)
    keep = np.flatnonzero(viol > 1e-6)
    cuts = [cuts[i] for i in keep]
    viol = viol[keep]
    rec["n_violated"] = len(cuts)

    zref, ref_opt = scip_reference(A, b, c, ref_tl)
    rec["ref_obj"], rec["ref_optimal"] = zref, ref_opt
    gap = (zref - z0) if zref is not None else None
    rec["root_gap"] = gap
    if not cuts:
        return rec

    eff = viol / np.array([np.linalg.norm(l) for l, _ in cuts])

    # single-cut gains
    gains, times, bad = [], [], 0
    for cut in cuts:
        z, dt, st = lp.with_cuts([cut])
        times.append(dt)
        if z is None:
            bad += 1
            gains.append(np.nan)
        else:
            gains.append(z - z0)
    g = np.asarray(gains)
    rec["single_failed_lps"] = bad
    rec["single_resolve_time_mean"] = float(np.mean(times))
    rec["single"] = {
        "best": float(np.nanmax(g)),
        "random_mean": float(np.nanmean(g)),
        "max_violation": float(g[int(np.argmax(viol))]),
        "max_efficacy": float(g[int(np.argmax(eff))]),
        "share_zero_gain": float(np.mean(g[np.isfinite(g)] <= 1e-9)),
    }

    # batches of k
    kk = min(k, len(cuts))
    def batch(idxs):
        z, dt, st = lp.with_cuts([cuts[i] for i in idxs])
        return (None if z is None else z - z0), dt
    out = {}
    out["top_violation"], tv = batch(np.argsort(-viol)[:kk])
    out["top_efficacy"], _ = batch(np.argsort(-eff)[:kk])
    out["top_single_gain"], _ = batch(np.argsort(-np.nan_to_num(g, nan=-1))[:kk])
    rs = [batch(rng.choice(len(cuts), kk, replace=False))[0] for _ in range(n_random)]
    rs = [v for v in rs if v is not None]
    out["random_mean"] = float(np.mean(rs)) if rs else None
    out["whole_pool"], tall = batch(np.arange(len(cuts)))
    rec["batch_resolve_time_topk"] = tv
    rec["whole_pool_resolve_time"] = tall

    # greedy sequential reference over the top-`greedy_cap` single-gain cuts
    cand = list(np.argsort(-np.nan_to_num(g, nan=-1))[:greedy_cap])
    chosen, zg = [], z0
    for _ in range(kk):
        best_j, best_z = None, zg
        for j in cand:
            z, _, _ = lp.with_cuts([cuts[i] for i in chosen] + [cuts[j]])
            if z is not None and z > best_z + 1e-9:
                best_j, best_z = j, z
        if best_j is None:
            break
        chosen.append(best_j)
        cand.remove(best_j)
        zg = best_z
    out["greedy_sequential"] = zg - z0
    out["greedy_picks"] = len(chosen)
    rec["batch_k"] = kk
    rec["batch"] = out

    if gap and gap > 1e-9:
        rec["gap_closed"] = {
            "single_" + key: v / gap for key, v in rec["single"].items()
            if key != "share_zero_gain"}
        rec["gap_closed"].update({
            "batch_" + key: (v / gap if v is not None else None)
            for key, v in out.items() if key != "greedy_picks"})
    return rec


# ------------------------------------------------------------------ summary
def summarize(recs):
    ok = [r for r in recs if r.get("n_violated")]
    lines = [f"instances: {len(recs)}, with violated cuts: {len(ok)}"]
    if not ok:
        return "\n".join(lines)
    def col(path):
        vals = []
        for r in ok:
            v = r
            for p in path:
                v = v.get(p) if isinstance(v, dict) else None
            if v is not None and np.isfinite(v):
                vals.append(v)
        return vals
    def fmt(path, pct=True):
        v = col(path)
        if not v:
            return "n/a"
        m, md = np.mean(v), np.median(v)
        return (f"mean {100*m:.2f}%  median {100*md:.2f}%" if pct
                else f"mean {m:.4g}  median {md:.4g}")
    lines += [
        f"pool size: {fmt(['pool_size'], False)}; violated at root: {fmt(['n_violated'], False)}",
        f"reference optimal on {sum(bool(r.get('ref_optimal')) for r in ok)}/{len(ok)}",
        f"share of cuts with zero single gain: {fmt(['single', 'share_zero_gain'])}",
        "", "root gap closed (share of ref - root LP):",
    ]
    for key in ["single_best", "single_random_mean", "single_max_violation",
                "single_max_efficacy", "batch_random_mean", "batch_top_violation",
                "batch_top_efficacy", "batch_top_single_gain",
                "batch_greedy_sequential", "batch_whole_pool"]:
        lines.append(f"  {key:26s} {fmt(['gap_closed', key])}")
    lines += ["", f"root LP time: {fmt(['root_lp_time'], False)} s; "
              f"single-cut re-solve: {fmt(['single_resolve_time_mean'], False)} s; "
              f"top-k re-solve: {fmt(['batch_resolve_time_topk'], False)} s; "
              f"generator: {fmt(['gen_time'], False)} s"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy", choices=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=10)
    ap.add_argument("--k", type=int, default=10, help="batch size (solver cap is 10)")
    ap.add_argument("--n_random", type=int, default=5)
    ap.add_argument("--greedy_cap", type=int, default=30)
    ap.add_argument("--ref_time", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, s, i, a.k, a.n_random, a.greedy_cap, a.ref_time)
            for s in a.seeds for i in range(a.n_instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run_instance, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "records": recs}, indent=1))
    s = summarize(recs)
    out.with_suffix(".md").write_text(f"# Cut opportunity: {a.tier}, seeds {a.seeds}\n\n```\n{s}\n```\n")
    print(s)


if __name__ == "__main__":
    main()
