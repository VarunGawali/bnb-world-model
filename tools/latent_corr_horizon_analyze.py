"""python tools/latent_corr_horizon_analyze.py results/latent_corr/horizon_dev.json  (exploratory)"""
import json, sys, warnings

import numpy as np

warnings.filterwarnings("ignore")
ARMS = ["A", "E", "B", "C", "R", "D"]


def val(row, arm, i):
    xs = [row["r"][f"{arm}{s}"][i] for s in range(3)]
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else np.nan


def main(path):
    R = json.load(open(path))
    rows = [(r["seed"], x) for r in R for x in r["rows"]]
    m = [(s, x) for s, x in rows if x["matched"]]
    inst = sorted({s for s, _ in m})
    print(f"matched targets (ancestor at distance 16): {len(m)//5} nodes on {len(inst)} instances "
          f"(per instance {[sum(1 for s, x in m if s == i and x['k'] == 8) for i in inst]})")
    print("\n== Same targets, k = 8..16: top-1 agreement / centred logit error (mean over seeds) ==")
    print("  k    " + "  ".join(f"{a:>13s}" for a in ARMS) + "   SB-probed")
    for k in (8, 10, 12, 14, 16):
        sel = [x for _, x in m if x["k"] == k]
        nsb = sum(1 for x in sel if x["r"]["A0"][3] is not None)
        print(f"  {k:3d}  " + "  ".join(f"{np.mean([val(x, a, 0) for x in sel]):.3f}/{np.mean([val(x, a, 2) for x in sel]):.3f}".rjust(13)
                                       for a in ARMS) + f"   {nsb}")
    print("\n  paired top-1 difference on the same targets (per-instance means; instances where diff > 0 / < 0):")
    for k in (8, 16):
        for a, b in (("C", "B"), ("C", "A"), ("C", "R"), ("D", "B"), ("C", "D")):
            per = []
            for i in inst:
                sel = [x for s, x in m if s == i and x["k"] == k]
                per.append(np.mean([val(x, a, 0) - val(x, b, 0) for x in sel]))
            per = np.array(per)
            print(f"   k={k:2d} {a}−{b}: {per.mean():+.3f}  ({int((per > 0).sum())}/{int((per < 0).sum())})")

    k8 = [(s, x) for s, x in rows if x["k"] == 8]
    print(f"\n== Staleness strata at k = 8 ({len(k8)} targets, all instances) ==")
    for key, lab in (("dlp", "LP-solution change D_LP"), ("jac", "fractional-set Jaccard distance"),
                     ("dint", "variables whose rounded LP value changed")):
        v = np.array([x[key] for _, x in k8], dtype=float)
        q = np.quantile(v, [0, 1 / 3, 2 / 3, 1])
        print(f" {lab}: tercile edges {np.round(q, 3).tolist()}")
        for t in range(3):
            sel = [(s, x) for s, x in k8 if q[t] <= x[key] <= q[t + 1]]
            line = f"  T{t+1} n={len(sel)} top1 " + " ".join(f"{a} {np.mean([val(x, a, 0) for _, x in sel]):.3f}" for a in ARMS)
            diffs = []
            for a, b in (("C", "B"), ("C", "A"), ("C", "R"), ("D", "B")):
                per = np.array([np.mean([val(x, a, 0) - val(x, b, 0) for s, x in sel if s == i] or [np.nan])
                                for i in sorted({s for s, _ in k8})])
                per = per[~np.isnan(per)]
                diffs.append(f"{a}−{b} {per.mean():+.3f} ({int((per > 0).sum())}/{int((per < 0).sum())})")
            print(line + " | " + " ".join(diffs))


if __name__ == "__main__":
    main(sys.argv[1])
