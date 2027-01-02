"""
Stage 4A.1 report from results/stage4/stage4a1_raw.json (spec: docs/research/stage4a1-reformulation.md §9).

    PYTHONPATH=. python tools/stage4a1_report.py
"""
import json
from pathlib import Path

import numpy as np

KS = ("5", "10", "20", "50")


def main():
    R = json.load(open("results/stage4/stage4a1_raw.json"))
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("Stage 4A.1 saved-data checks — exploratory (spec committed before execution)\n")
    # ---------------- check 1
    c1 = R["check1"]
    P("== Check 1: initial-slope decomposition (Stage 4A parents; 1600-1644) ==")
    nz = np.array([[r["nZfrac"], r["nZlo"], r["nZhi"]] for r in c1])
    P(f"parents {len(c1)}; zero-reduced-cost free columns per parent: fractional median {np.median(nz[:, 0]):.0f}, "
      f"at lower bound median {np.median(nz[:, 1]):.0f} (mean {nz[:, 1].mean():.2f}, parents with any {np.mean(nz[:, 1] > 0):.3f}), "
      f"at upper bound median {np.median(nz[:, 2]):.0f} (mean {nz[:, 2].mean():.2f}, any {np.mean(nz[:, 2] > 0):.3f})")
    rows = [dict(x, seed=r["seed"]) for r in c1 for x in r["c"]]
    err = max(abs(x["s0"] - x["s0_ref"]) for x in rows)
    P(f"identity check: max |s0(decomposition) − s0(child_eval)| = {err:.2e}")
    for dname in ("exact", "local"):
        for side, sname in ((0, "up"), (1, "down")):
            for traj, tn in ((0, "A-3 traj"), (1, "SB3 traj"), (None, "all")):
                X = [x for x in rows if x["dir"] == dname and x["side"] == side and (traj is None or x["seed"] % 2 == traj)]
                if not X:
                    continue
                f = lambda k: np.mean([x[k] for x in X])
                neg = [x for x in X if x["s0"] <= 0]
                rest = {k: np.mean([x["s0"] + x[k] > 0 for x in neg]) if neg else np.nan for k in ("slack", "frac", "lo", "hi")}
                P(f"  {dname:5s} {sname:4s} {tn:8s} n {len(X):6d}: direct {f('direct'):.3f} slack {f('slack'):.3f} frac {f('frac'):.3f} "
                  f"lo {f('lo'):.4f} hi {f('hi'):.4f} | s0 <= 0: {len(neg) / len(X):.3f}; removing alone restores s0 > 0: "
                  + " ".join(f"{k} {v:.3f}" for k, v in rest.items()))
    # ---------------- check 2
    c2 = R["check2"]
    P("\n== Check 2: recovered child duals (recorded parent -> recorded child of the chosen branch) ==")
    npar = sum(x["n_parent"] for x in c2)
    allrows = [r for x in c2 for r in x["rows"]]
    fails = {}
    for x in c2:
        for k, v in x["fail"].items():
            fails[k] = fails.get(k, 0) + v
    P(f"parents {npar}; children sought {2 * npar}; matched {len(allrows)} ({len(allrows) / (2 * npar):.1%}); failures {fails}")
    for side, sn in ((0, "up"), (1, "down")):
        k = [r for r in allrows if r["side"] == side]
        P(f"  matched {sn}: {len(k)} ({len(k) / npar:.1%} of parents)")
    fr = np.array([r["full_recovery"] for r in allrows])
    P(f"sanity: full recovery D_c(y_child) median {np.nanmedian(fr):.6f}, min {np.nanmin(fr):.6f}")
    P("selection bias: only children of the trajectory's chosen variable that were later processed and recorded "
      "(depth > 3, >= 2 fractional); unprocessed (node limit / pruned / integral) children and alternative candidates are absent.")
    for grp, sel in (("all", lambda r: True), ("up", lambda r: r["side"] == 0), ("down", lambda r: r["side"] == 1),
                     ("A-3 traj", lambda r: r["traj"] == "a3"), ("SB3 traj", lambda r: r["traj"] == "sb3")):
        X = [r for r in allrows if sel(r)]
        if not X:
            continue
        m = lambda f: float(np.nanmean([f(r) for r in X]))
        P(f"\n-- {grp} (pairs {len(X)}; true gain median {np.median([r['g'] for r in X]):.3f}) --")
        P(f"  sparsity: rows changed (|Δy| > 1e-6) {m(lambda r: r['frac_changed']):.3f} of 500 "
          f"(median count {np.median([r['n_changed'] for r in X]):.0f}); priced rows in parent median {np.median([r['n_priced_parent'] for r in X]):.0f}")
        P(f"  concentration: share of ‖Δy‖₁ in top 5 / 10 / 20 rows: {m(lambda r: r['top_share']['5']):.3f} / "
          f"{m(lambda r: r['top_share']['10']):.3f} / {m(lambda r: r['top_share']['20']):.3f}")
        P(f"  locality (incident rows / 2-hop rows / rest): mass {m(lambda r: r['loc_mass'][0]):.3f} / {m(lambda r: r['loc_mass'][1]):.3f} / "
          f"{m(lambda r: r['loc_mass'][2]):.3f}; rows in class {m(lambda r: r['loc_rows'][0]):.0f} / {m(lambda r: r['loc_rows'][1]):.0f} / "
          f"{m(lambda r: r['loc_rows'][2]):.0f}; changed rows {m(lambda r: r['loc_changed'][0]):.1f} / {m(lambda r: r['loc_changed'][1]):.1f} / "
          f"{m(lambda r: r['loc_changed'][2]):.1f}")
        P(f"  active-set transitions per pair: priced -> 0 {m(lambda r: r['pos_to_zero']):.1f}, 0 -> priced {m(lambda r: r['zero_to_pos']):.1f}")
        P("  gain recovery R(S) (copy y_child on S; mean; random same-size subsets in brackets):")
        P("    top-k |Δy|: " + "  ".join(f"k={k}: {m(lambda r: r['rec_top'][k]):.3f} [{m(lambda r: r['rnd_top'][k]):.3f}]" for k in KS))
        P(f"    incident rows: {m(lambda r: r['rec_R0']):.3f} [{m(lambda r: r['rnd_R0']):.3f}]   incident + 2-hop rows: "
          f"{m(lambda r: r['rec_R01']):.3f} [{m(lambda r: r['rnd_R01']):.3f}]")
        P("    share of pairs with any recovery (> 1%): " + "  ".join(
            f"top{k} {np.mean([r['rec_top'][k] > 0.01 for r in X]):.3f}" for k in KS) +
          f"  incident {np.mean([r['rec_R0'] > 0.01 for r in X]):.3f}")
    Path("results/stage4/stage4a1_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
