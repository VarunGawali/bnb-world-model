"""
Stage 4A.3 D1-D5 report (docs/research/stage4a3-economic-events.md §7).

    PYTHONPATH=. python tools/stage4a3_report.py
"""
import json
from pathlib import Path

import numpy as np

SEL = [str(s) for s in range(1640, 1645)]
FAMS = ("incident", "nonincident", "columns", "all")
SHARES = ("0.5", "0.8", "0.9", "0.95")


def main():
    R = json.load(open("results/stage4/stage4a3_raw.json"))
    X, D = R["d13"], R["d24"]
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("Stage 4A.3 D1-D5 — exploratory; amended spec committed before execution\n")
    P(f"== D1: economic concentration (matched chosen children, n = {len(X)}; Σ entities − g: max |err| "
      f"{max(abs(x['sum_err']) for x in X):.1e}) ==")
    for side, sn in ((None, "both sides"), (0, "up"), (1, "down")):
        Y = [x for x in X if side is None or x["side"] == side]
        P(f"-- {sn} (n {len(Y)}) --")
        for f in FAMS:
            sh = np.array([x["share"][f] for x in Y])
            ks = {p: np.array([x["k"][f][p] for x in Y]) for p in SHARES}
            P(f"  {f:12s} share of g median {np.nanmedian(sh):.3f} | k50/k80/k90/k95 median "
              + "/".join(f"{np.median(ks[p]):.0f}" for p in SHARES) + "  p90 " + "/".join(f"{np.quantile(ks[p], .9):.0f}" for p in SHARES))
    k90 = np.median([x["k"]["all"]["0.9"] for x in X])
    P(f"D1 gate (median k90 all <= 64): {k90:.0f} -> {'PASS' if k90 <= 64 else 'FAIL'}")

    P("\n== D3: gain-weighted recall R_K (mean over children) ==")
    names = ("random", "weight", "proximity", "proposed", "hindsight")
    for side, sn in ((None, "both sides"), (0, "up"), (1, "down")):
        Y = [x for x in X if side is None or x["side"] == side]
        P(f"-- {sn} --")
        for f in FAMS:
            for K in (16, 32, 64):
                vals = {nm: np.nanmean([x["recall"][f"{f}_{nm}_{K}"] for x in Y]) for nm in names}
                P(f"  {f:12s} K={K:2d}: " + "  ".join(f"{nm} {vals[nm]:.3f}" for nm in names))
    vals = {nm: np.nanmean([x["recall"][f"all_{nm}_64"] for x in X]) for nm in names}
    ok = vals["proposed"] >= 0.5 and vals["proposed"] > vals["weight"] and vals["proposed"] > vals["proximity"]
    P(f"D3 gate (proposed R64 all >= 0.5 and beats weight- and proximity-only): proposed {vals['proposed']:.3f}, weight {vals['weight']:.3f}, "
      f"proximity {vals['proximity']:.3f} -> {'PASS' if ok else 'FAIL'}")
    glob = {nm: np.nanmean([x["recall"][f"{f}_{nm}_64"] for x in X for f in ("nonincident", "columns")]) for nm in names}
    P("  global families (non-incident rows + columns, averaged) R64: " + "  ".join(f"{nm} {glob[nm]:.3f}" for nm in names))

    P("\n== D2: component-replacement oracles on G-rel (selection 1640-1644; recovery of A-3 -> SB3 regret; mean of 3 seeds) ==")
    for name in ("G-rel", "O1", "O2", "O3", "O4", "O5"):
        r = D[f"D2_{name}"]
        P(f"  {name:6s} mean {100 * np.mean([r[s] for s in SEL]):6.1f}%   " + " ".join(f"{s}:{100 * r[s]:+.1f}%" for s in SEL))
    P("\n== D4a: interpolation ĝ = (1−α) ĝ_G-rel + α g_true ==")
    for a in ("0", "0.25", "0.5", "0.75", "1.0"):
        r = D[f"D4a_{a}"]
        P(f"  α={a:5s} recovery mean {100 * np.mean([r[s] for s in SEL]):6.1f}%   " + " ".join(f"{s}:{100 * r[s]:+.1f}%" for s in SEL))
    P("== D4b: synthetic multiplicative log-normal errors on true gains (recovery mean over instances) ==")
    for kind in ("node", "side", "cand", "indep"):
        P(f"  {kind:6s} " + "  ".join(f"σ={sg}: {100 * np.mean([D[f'D4b_{kind}_{sg}'][s] for s in SEL]):6.1f}%" for sg in ("0.05", "0.1", "0.2", "0.3")))
    vv = D["D4c_var_node_cand_side_resid_total"]
    P(f"== D4c: G-rel log-error variance: node {vv[0]:.3f}, candidate {vv[1]:.3f}, side {vv[2]:.3f}, cand×side residual {vv[3]:.3f} (total {vv[4]:.3f}); "
      f"ranking-relevant (cand + resid) s.d. ≈ {np.sqrt(vv[1] + vv[3]):.3f}")
    Path("results/stage4/stage4a3_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
