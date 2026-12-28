"""Analyse Phase A of CPU test 3 against results/latent_prop/preregistration.md.

python tools/latent_prop_analyze.py results/latent_prop/offline_medium.jsonl
"""
import json, sys, warnings
warnings.filterwarnings('ignore')

import numpy as np
from scipy.stats import wilcoxon

ARMS = ["copy", "dynz", "dyn", "noise"]
KS = ["1", "2", "4", "8", "16"]


def reg(row, j):
    s = row["sb"]; b = max(s.values())
    v = s.get(str(j))
    return np.nan if v is None or b <= 0 else 1 - v / b


def pw(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = ~(np.isnan(a) | np.isnan(b)); d = a[ok] - b[ok]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return d.mean(), int((d > 0).sum()), int((d < 0).sum()), p


def main(path):
    R = [json.loads(l) for l in open(path)]
    print(f"instances {len(R)}; deep nodes {sum(len(r['rows']) for r in R)}; "
          f"SB-sampled {sum(sum('sb' in x for x in r['rows']) for r in R)}")
    print(f"encoder {1000*np.mean([r['t_encode'] for r in R]):.0f} ms/call; full-V dyn step "
          f"{1000*np.nanmean([r['t_full_step'] or np.nan for r in R]):.1f} ms; lazy chain ms by k: " +
          " ".join(f"k{k} {1000*np.mean([r['t_lazy'][k] for r in R if k in r['t_lazy']]):.1f}" for k in KS))
    print(f"mean candidates per deep node {np.mean([x['nF'] for r in R for x in r['rows']]):.0f}")

    # per-instance means
    inst = []
    for r in R:
        rows = r["rows"]; sb = [x for x in rows if "sb" in x]
        m = dict(pc0_t1=np.mean([x["pc0"] == x["fresh"] for x in rows]),
                 fresh_reg=np.nanmean([reg(x, x["fresh"]) for x in sb]),
                 pc0_reg=np.nanmean([reg(x, x["pc0"]) for x in sb]))
        for k in KS:
            rr = [x for x in rows if k in x["k"]]
            ss = [x for x in sb if k in x["k"]]
            for a in ARMS:
                m[(k, a, "n")] = len(rr)
                for met in ("top1", "top5", "rho", "cos_h", "cos_z"):
                    m[(k, a, met)] = np.nanmean([x["k"][k][a][met] for x in rr]) if rr else np.nan
                m[(k, a, "reg")] = np.nanmean([reg(x, x["k"][k][a]["ch"]) for x in ss]) if ss else np.nan
        inst.append(m)
    g = lambda key: np.array([m[key] for m in inst], dtype=float)
    fr, pr = g("fresh_reg"), g("pc0_reg")
    print(f"\nreferences: fresh v3 SB regret {np.nanmean(fr):.3f} | PC-0 SB regret {np.nanmean(pr):.3f} "
          f"| PC-0 top-1 agreement with fresh {np.mean(g('pc0_t1')):.3f}")

    print("\n== Arms by ancestral distance k (instance means) ==")
    print("  k   arm    n/inst  top1   top5   rho    cos_h  cos_z  SBregret  recovered(PC0->fresh, ratio of means)")
    for k in KS:
        for a in ARMS:
            rg = g((k, a, "reg"))
            rec = (np.nanmean(pr) - np.nanmean(rg)) / (np.nanmean(pr) - np.nanmean(fr))
            print(f"  {k:3s} {a:6s} {np.mean(g((k,a,'n'))):6.0f}  {np.nanmean(g((k,a,'top1'))):.3f}  "
                  f"{np.nanmean(g((k,a,'top5'))):.3f}  {np.nanmean(g((k,a,'rho'))):.3f}  "
                  f"{np.nanmean(g((k,a,'cos_h'))):.3f}  {np.nanmean(g((k,a,'cos_z'))):.3f}  "
                  f"{np.nanmean(rg):.3f}     {rec:+.2f}")

    print("\n== Gate A (k = 4; k = 2, 8 shown) ==")
    for k in ("2", "4", "8"):
        d1 = pw(g((k, "dyn", "top1")), g((k, "copy", "top1")))
        d2 = pw(g((k, "copy", "reg")), g((k, "dyn", "reg")))   # >0 = dyn lower regret
        d3 = pw(g((k, "dyn", "top1")), g((k, "noise", "top1")))
        rec = (np.nanmean(pr) - np.nanmean(g((k, "dyn", "reg")))) / (np.nanmean(pr) - np.nanmean(fr))
        lazy = 1000 * np.mean([r["t_lazy"][k] for r in R if k in r["t_lazy"]])
        c1 = d1[0] >= 0.05 and d1[1] >= 8
        c2 = d2[0] > 0 and d2[1] >= 7
        c3 = d3[1] >= 8
        c4 = rec >= 0.5
        c5 = lazy <= 10
        print(f" k={k}: 1 dyn-copy top1 {d1[0]:+.3f} ({d1[1]}/{d1[2]}, p {d1[3]:.3f}) {c1} | "
              f"2 regret copy-dyn {d2[0]:+.3f} ({d2[1]}/{d2[2]}, p {d2[3]:.3f}) {c2} | "
              f"3 dyn-noise top1 {d3[0]:+.3f} ({d3[1]}/{d3[2]}) {c3} | 4 dyn recovers {rec:+.2f} {c4} | "
              f"5 lazy {lazy:.1f} ms {c5} -> {'PASS' if all([c1, c2, c3, c4, c5]) else 'fail'}")
    for k in KS:
        rec = (np.nanmean(pr) - np.nanmean(g((k, "copy", "reg")))) / (np.nanmean(pr) - np.nanmean(fr))
        print(f"  copy recovers at k={k}: {rec:+.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
