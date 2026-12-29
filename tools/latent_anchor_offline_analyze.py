"""Analyse CPU test 6 Stage 0 (anchor-depth ablation, offline).

python tools/latent_anchor_offline_analyze.py results/latent_corr/anchor_offline_dev.json
"""
import json, sys
import numpy as np
from scipy.stats import wilcoxon

from tools.latent_anchor_offline import ARMS, BUCKETS, DEPTHS

R = json.load(open(sys.argv[1]))
R.sort(key=lambda r: r["seed"])
S = 3


def inst_metric(r, D, arm, which, buckets=None):
    """Seed-averaged instance mean: which = 'agree' | 'lerr' | 'reg'."""
    vals = []
    for s in range(S):
        acc = r["agg"][f"{D}|{arm}{s}"]
        tot = [0, 0.0, 0.0, 0.0, 0]
        for b, a in acc.items():
            if buckets is not None and int(b) not in buckets:
                continue
            tot = [x + y for x, y in zip(tot, a)]
        if which == "reg":
            vals.append(tot[3] / tot[4] if tot[4] else np.nan)
        else:
            vals.append((tot[1] if which == "agree" else tot[2]) / tot[0] if tot[0] else np.nan)
    return float(np.nanmean(vals))


fresh = np.array([r["probed"]["fresh"] for r in R]); pc0 = np.array([r["probed"]["pc0"] for r in R])
print(f"instances {len(R)}; probed nodes {sum(r['probed']['n'] for r in R)}; SB regret fresh {fresh.mean():.3f}, PC-0 {pc0.mean():.3f}")
for D in DEPTHS:
    print(f"\n== anchor depth {D} (max {2 ** (D + 1) - 1} encodings) ==")
    reg = {a: np.array([inst_metric(r, D, a, "reg") for r in R]) for a in ARMS}
    agr = {a: np.array([inst_metric(r, D, a, "agree") for r in R]) for a in ARMS}
    ler = {a: np.array([inst_metric(r, D, a, "lerr") for r in R]) for a in ARMS}
    for a in ARMS:
        rec = (pc0.mean() - reg[a].mean()) / (pc0.mean() - fresh.mean())
        print(f"  {a}: recovery {100 * rec:5.1f}%  SB regret {reg[a].mean():.3f}  top-1 agree {agr[a].mean():.3f}  logit err {ler[a].mean():.3f}")
    for a, b in (("C", "B"), ("C", "D"), ("C", "A"), ("C", "R"), ("D", "B")):
        dr = reg[b] - reg[a]; da = agr[a] - agr[b]
        p = wilcoxon(dr).pvalue if np.any(dr != 0) else 1.0
        print(f"    {a} vs {b}: regret better by {dr.mean():+.3f} ({int((dr > 0).sum())}/{int((dr < 0).sum())}, p {p:.3f}); "
              f"agreement {da.mean():+.3f} ({int((da > 0).sum())}/{int((da < 0).sum())})")
    print("  top-1 agreement by distance from anchor (" + ", ".join(f"{lo}-{hi}" for lo, hi in BUCKETS) + "):")
    for a in ARMS:
        row = []
        for i in range(len(BUCKETS)):
            v = [inst_metric(r, D, a, "agree", buckets={i}) for r in R]
            n = sum(sum(r["agg"][f"{D}|{a}{s}"].get(str(i), [0])[0] for s in range(S)) for r in R) // S
            row.append(f"{np.nanmean(v):.3f} (n={n})" if n else "   -   ")
        print(f"    {a}: " + "  ".join(row))
