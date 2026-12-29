"""Analysis for the A-3 + periodic LP diving experiment
(pre-registered in results/latent_corr/dive_preregistration.md).

    python tools/dive_analyze.py results/latent_corr/dive_medium.jsonl \
        --scip results/latent_corr/revalidation_medium.jsonl
"""
import argparse, json
import numpy as np
from scipy.stats import wilcoxon
from tools.revalidate_controlled_analyze import best_lb_t, best_ub_t, primal_integral, holm

ARMS = ["A3", "A3dive", "pc0dive", "scip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--scip", required=True)
    ap.add_argument("--tl", type=float, default=300.0)
    a = ap.parse_args()
    TL = a.tl
    R = {}
    rows = [json.loads(l) for l in open(a.path)]
    scip = [r for r in map(json.loads, open(a.scip)) if r["arm"] == "scip"]
    for r in rows + scip:
        if r["bound"] is not None:                      # termination state appended (as in the revalidation)
            last_it = r["log"][-1][4] if r["log"] else 0
            r["log"].append([r["nodes"], r["bound"], r["obj"], None, last_it, min(r["wall"], TL)])
        R.setdefault(r["seed"], {})[r["arm"]] = r
    seeds = sorted(s for s in R if all(x in R[s] for x in ARMS))
    n = len(seeds)
    print(f"instances {seeds} (n = {n})")
    mism = [s for s in seeds if len({R[s][x]["sha"] for x in ARMS}) > 1]
    print(f"instance hash mismatches (SCIP reuse): {mism or 'none'}")
    B = [x for x in ARMS if x != "scip"]
    viol = [(s, x) for s in seeds for x in ARMS if R[s][x]["thread_violations"]]
    print(f"thread violations: {viol or 'none'}; load1 before "
          f"{min(R[s][x]['load1_before'] for s in seeds for x in B):.2f}–{max(R[s][x]['load1_before'] for s in seeds for x in B):.2f}; "
          f"basis modes {sorted({str(R[s][x].get('basis_mode')) for s in seeds for x in B})}")
    bad = [(s, x) for s in seeds for x in ARMS if R[s][x]["obj"] is not None and R[s][x]["bound"] > R[s][x]["obj"] + 1e-6]
    print(f"certification (LB ≤ incumbent): {'ok' if not bad else bad}; statuses "
          f"{ {x: sorted({R[s][x]['status'] for s in seeds}) for x in ARMS} }")
    rej = sum(R[s][x]["dive"].get("root_dive_rejected", 0) + R[s][x]["dive"].get("node_dive_rejected", 0)
              for s in seeds for x in ("A3dive", "pc0dive"))
    print(f"dive covers rejected by the independent check: {rej}")

    L0 = {s: R[s]["A3"]["log"][0][1] for s in seeds}
    US = {s: min(best_ub_t(R[s][x]["log"], TL) or np.inf for x in ARMS) for s in seeds}
    gc = lambda s, v: np.nan if v is None else 100 * (v - L0[s]) / (US[s] - L0[s])
    pg = lambda s, u: 100.0 if u is None else 100 * (u - US[s]) / abs(US[s])   # no incumbent = 100%

    def vals(f):
        return {x: np.array([f(s, x) for s in seeds], float) for x in ARMS}

    def table(name, V, refs, fmt="{:8.3f}"):
        print(f"\n== {name} ==")
        for x in ARMS:
            line = f"  {x:7s} " + fmt.format(np.nanmean(V[x]))
            for ref in refs:
                if x == ref:
                    continue
                d = V[x] - V[ref]
                if np.all(np.isnan(d)):
                    continue
                dd = d[~np.isnan(d)]
                p = wilcoxon(dd).pvalue if len(dd) >= 6 and np.any(dd != 0) else np.nan
                line += f" | vs {ref} {np.nanmean(d):+8.3f} ({int((d > 0).sum())}/{int((d < 0).sum())}) p {p:.4f}"
            print(line)
        return V

    refs = ("A3", "scip")
    LB = {t: table(f"LB @ {t} s (% gap closed; L0 = root LP, U* = best of all arms)",
                   vals(lambda s, x, t=t: gc(s, best_lb_t(R[s][x]["log"], t))), refs) for t in (60, 120, 300)}
    PG = {t: table(f"primal gap @ {t} s (% vs U*, lower is better; none = 100)",
                   vals(lambda s, x, t=t: pg(s, best_ub_t(R[s][x]["log"], t))), refs) for t in (10, 30, 60, 120, 300)}
    PI = table(f"primal integral [0, {TL:.0f} s] (lower is better)",
               vals(lambda s, x: primal_integral(R[s][x]["log"], US[s], TL)), refs, "{:8.4f}")
    table(f"proven gap @ {TL:.0f} s (%, lower is better)",
          vals(lambda s, x: 100 * (R[s][x]["obj"] - best_lb_t(R[s][x]["log"], TL)) / abs(R[s][x]["obj"])), refs)
    table("nodes", vals(lambda s, x: R[s][x]["nodes"]), ("A3",), "{:8.0f}")
    table("A3dive vs pc0dive (LB @ 300 s)", LB[300], ("pc0dive",))

    print("\n== dual-bound trade-off of diving (A3dive − A3, % gap closed) ==")
    for t in (60, 120, 300):
        d = LB[t]["A3dive"] - LB[t]["A3"]
        print(f"  @ {t:3d} s: {d.mean():+.3f} (median {np.median(d):+.3f}, {int((d > 0).sum())}/{int((d < 0).sum())})")

    print("\n== diving activity ==")
    for x in ("A3dive", "pc0dive"):
        D = [R[s][x]["dive"] for s in seeds]
        hits = [d.get("node_dive_hits", 0) for d in D]
        print(f"  {x:7s} root dive {np.mean([d.get('root_dive_time', 0) for d in D]):5.1f} s, improved incumbent on "
              f"{sum(bool(d.get('root_dive_improved')) for d in D)}/{n} | node dives {np.mean([d.get('node_dives', 0) for d in D]):6.1f}"
              f" / run, {np.mean([d.get('node_dive_time', 0) for d in D]):5.1f} s ({100 * np.mean([d.get('node_dive_time', 0) for d in D]) / TL:4.1f}% of {TL:.0f} s)"
              f" | incumbent-improving node dives {np.mean(hits):4.1f} / run (total {sum(hits)})")

    print("\n== primal-gap progression (mean %, lower is better) ==")
    ts = (5, 10, 30, 60, 120, 180, 240, 300)
    print("  t (s)   " + " ".join(f"{t:>6d}" for t in ts))
    for x in ARMS:
        print(f"  {x:7s} " + " ".join(f"{np.mean([pg(s, best_ub_t(R[s][x]['log'], t)) for s in seeds]):6.2f}" for t in ts))

    print("\n== pre-registered primary claims (Holm over 3; pass = right direction, ≥ 7/10, Holm p < 0.05) ==")
    claims = [("A3dive primal gap @ 300 s < A3", PG[300]["A3"] - PG[300]["A3dive"]),
              ("A3dive primal integral < SCIP", PI["scip"] - PI["A3dive"]),
              ("A3dive LB @ 300 s > SCIP", LB[300]["A3dive"] - LB[300]["scip"])]
    ps = np.array([wilcoxon(d).pvalue if np.any(d != 0) else 1.0 for _, d in claims])
    for (name, d), p, ph in zip(claims, ps, holm(ps)):
        ok = d.mean() > 0 and (d > 0).sum() >= 7 and ph < 0.05
        print(f"  {name}: improvement {d.mean():+.4f} ({int((d > 0).sum())}/{int((d < 0).sum())}) p {p:.4f} Holm {ph:.4f} → {'PASS' if ok else 'FAIL'}")
    d = PG[300]["scip"] - PG[300]["A3dive"]
    print(f"  (secondary) A3dive primal gap @ 300 s vs SCIP: improvement {d.mean():+.3f} ({int((d > 0).sum())}/{int((d < 0).sum())})")


if __name__ == "__main__":
    main()
