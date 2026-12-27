"""
Cut-intervention smoke test (CPU): is there a usable, diverse candidate pool?

Per instance, at the root LP:
  * Gomory pool (generate_root_gomory_cuts, up to 50) and zero-half pool
    (separate_fast, up to 50): count, distinct, violated at x*, efficacy
    (violation / ||lhs||), density, pairwise max cosine.
  * Bound lift (one round, all violated cuts of a family; top-8 by efficacy;
    both families together) and zero-half multi-round lift (10 rounds x 20).
  * Lift reported in absolute units, as % of (U - L0) and, where a 2,000-node
    reference run exists (results/root_intervention), as % of the bound
    progress that 2,000 nodes of v3 branching achieve (LB2000 - L0).
  * Validity spot check: every cut must hold at the reference incumbent.

python tools/cut_smoke.py --tier medium --seeds 750030 ... --out results/cut_smoke/medium.json
"""
import argparse, json, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    import highspy
    from bnb_wm.solver.gomory import generate_root_gomory_cuts
    from bnb_wm.solver.lp_backend import LPBackend
    from bnb_wm.solver.zerohalf import separate_fast
    from tools.run_benchmark import instance

    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--ref", default="results/root_intervention/medium.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = {}
    if a.ref and Path(a.ref).exists():
        for line in open(a.ref):
            r = json.loads(line)
            if r["arm"] == "A":
                ref[r["seed"]] = r

    def lp_with(A, b, c, cuts):
        lpb = LPBackend(highspy, A, b, c)
        if cuts:
            lpb.commit_cuts([SimpleNamespace(lhs=np.asarray(l, float), rhs=float(r)) for l, r in cuts])
        n = A.shape[1]
        return lpb.solve(np.zeros(n), np.ones(n), None)

    def stats(cuts, x):
        if not cuts:
            return dict(n=0)
        L = np.array([np.asarray(l, float) for l, _ in cuts]); R = np.array([r for _, r in cuts])
        viol = R - L @ x
        eff = viol / np.linalg.norm(L, axis=1)
        Ln = L / np.linalg.norm(L, axis=1, keepdims=True)
        cos = Ln @ Ln.T; np.fill_diagonal(cos, -1)
        distinct = len({(l.tobytes(), r) for l, r in zip(L, R)})
        return dict(n=len(cuts), distinct=distinct, violated=int((viol > 1e-6).sum()),
                    eff_max=float(eff.max()), eff_med=float(np.median(eff)),
                    density=float((L != 0).mean()), maxcos_med=float(np.median(cos.max(1))))

    out = []
    for sd in a.seeds:
        A, b, c = instance(a.tier, sd, 0)
        A = np.asarray(A, float); b = np.asarray(b, float); c = np.asarray(c, float)
        r0 = lp_with(A, b, c, [])
        L0, x0 = r0.obj, r0.x
        # reference incumbent: 2,000-node v3 run if available, else greedy rounding
        if sd in ref:
            U = ref[sd]["obj"]; LB2k = ref[sd]["bound"]
        else:
            sol = (x0 >= 0.5).astype(float)
            while (A @ sol < 1 - 1e-9).any():
                unc = A @ sol < 1 - 1e-9
                g = (A[unc] > 0).sum(0) / np.maximum(c, 1e-12); g[sol > 0.5] = 0
                sol[int(np.argmax(g))] = 1
            U, LB2k = float(c @ sol), None
        t = time.perf_counter()
        gom = generate_root_gomory_cuts(A, b, c, highspy, max_cuts=50, time_limit=60.0) or []
        tg = time.perf_counter() - t
        t = time.perf_counter()
        zh = [(l, r) for l, r, _, _ in separate_fast(A, x0, max_cuts=50)]
        tz = time.perf_counter() - t
        gom_v = [(l, r) for l, r in gom if r - np.asarray(l) @ x0 > 1e-6]

        def top(cuts, k):
            if not cuts:
                return []
            e = [(r - np.asarray(l) @ x0) / np.linalg.norm(l) for l, r in cuts]
            return [cuts[i] for i in np.argsort(e)[::-1][:k]]

        def lift(cuts):
            if not cuts:
                return 0.0
            r = lp_with(A, b, c, cuts)
            return (r.obj - L0) if r.status == "optimal" else float("nan")

        lifts = dict(gom_all=lift(gom_v), gom_top8=lift(top(gom_v, 8)), zh_all=lift(zh),
                     zh_top8=lift(top(zh, 8)), both_all=lift(gom_v + zh))
        # zero-half multi-round
        pool, x, lb = [], x0, L0
        for _ in range(10):
            new = [(l, r) for l, r, _, _ in separate_fast(A, x, max_cuts=20)]
            if not new:
                break
            pool += new
            rr = lp_with(A, b, c, pool)
            if rr.status != "optimal":
                break
            x, lb = rr.x, rr.obj
        lifts["zh_10rounds"] = lb - L0
        # validity spot check at the incumbent (if we have the solution vector we use the greedy one)
        inc = None
        if sd not in ref:
            inc = sol
        bad = 0
        if inc is not None:
            bad = sum(float(np.asarray(l) @ inc) < r - 1e-9 for l, r in gom + zh + pool)
        rec = dict(seed=sd, L0=L0, U=U, LB2000=LB2k, gap=U - L0,
                   bnb2k=(LB2k - L0) if LB2k is not None else None,
                   gomory=stats(gom, x0), gomory_time=tg, zerohalf=stats(zh, x0), zh_time=tz,
                   zh_rounds_cuts=len(pool), lifts=lifts, invalid_at_incumbent=bad)
        out.append(rec)
        f = lambda v: f"{v:.4f}"
        print(sd, "gom", rec["gomory"].get("violated", 0), "/", rec["gomory"].get("n", 0),
              "zh", rec["zerohalf"].get("n", 0), "| lift abs", {k: round(v, 4) for k, v in lifts.items()},
              "| %gap zh10", f(100 * lifts["zh_10rounds"] / (U - L0)),
              "| %of 2k-node progress zh10", f(100 * lifts["zh_10rounds"] / rec["bnb2k"]) if rec["bnb2k"] else "-",
              "| invalid", bad, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
