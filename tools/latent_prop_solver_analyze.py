"""Analyse CPU test 5 (results/latent_corr/solver_preregistration.md).

python tools/latent_prop_solver_analyze.py results/latent_corr/solver_medium.jsonl
"""
import json, sys, warnings

import numpy as np
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
ARMS = ["P0", "P1", "P2", "P3", "P4", "P5"]
LAB = {"P0": "hybrid (PC-0 below 6)", "P1": "full v3", "P2": "anchor direct scorer", "P3": "recursive copy+G",
       "P4": "pretrained dyn+G", "P5": "new transition+G"}
T = 120.0


def at(log, col, budget):
    v = log[0][1]
    for row in log:
        if row[col] <= budget:
            v = row[1]
        else:
            break
    return v


def auc(log, Tmax, L0, gap):
    pts = [(row[5], 100 * (row[1] - L0) / gap) for row in log if row[5] <= Tmax]
    if not pts:
        return 0.0
    area, (tp, vp) = 0.0, pts[0]
    for t, v in pts[1:]:
        area += vp * (t - tp); tp, vp = t, v
    area += vp * (Tmax - tp)
    return area / Tmax


def main(path):
    R = {}
    for l in open(path):
        r = json.loads(l); R.setdefault(r["seed"], {})[r["arm"]] = r
    seeds = sorted(s for s in R if all(a in R[s] for a in ARMS))
    man = {json.loads(l)["sha"] for l in open("results/latent_corr/manifest.jsonl")}
    print(f"complete instances {len(seeds)}; hash overlap with fit/val/dev: "
          f"{sum(R[s]['P0']['sha'] in man for s in seeds)}; distinct hashes {len({R[s]['P0']['sha'] for s in seeds})}")
    L0 = {s: R[s]["P0"]["log"][0][1] for s in seeds}
    U0 = {}
    for s in seeds:
        ubs = [row[2] for row in R[s]["P0"]["log"] if row[2] is not None and np.isfinite(row[2])]
        U0[s] = ubs[0]
    pp = lambda s, v: 100 * (v - L0[s]) / (U0[s] - L0[s])
    bad = [(s, a) for s in seeds for a in ARMS
           if R[s][a]["obj"] is not None and R[s][a]["bound"] is not None and R[s][a]["bound"] > R[s][a]["obj"] + 1e-6]
    print(f"certification: runs with LB > incumbent: {bad or 'none'}; statuses {sorted({R[s][a]['status'] for s in seeds for a in ARMS})}")

    def table(name, f):
        vals = {a: np.array([f(s, a) for s in seeds]) for a in ARMS}
        print(f"\n== {name} (% of initial gap; mean, Δ vs hybrid, wins/losses, Wilcoxon p) ==")
        for a in ARMS:
            d = vals[a] - vals["P0"]
            p = wilcoxon(d).pvalue if a != "P0" and np.any(d != 0) else np.nan
            print(f"  {a} {LAB[a]:22s} {vals[a].mean():7.3f}  Δ {d.mean():+.3f}  ({int((d > 0).sum())}/{int((d < 0).sum())})  p {p:.3f}")
        return vals

    prim = table(f"PRIMARY: LB at {T:.0f} s wall", lambda s, a: pp(s, at(R[s][a]["log"], 5, T)))
    for t in (60, 180):
        table(f"LB at {t} s", lambda s, a, t=t: pp(s, at(R[s][a]["log"], 5, t)))
    table(f"LB-time AUC over [0, {T:.0f} s]", lambda s, a: auc(R[s][a]["log"], T, L0[s], U0[s] - L0[s]))
    nodes = {}
    for n in (500, 1000, 2000):
        nodes[n] = table(f"LB at {n} nodes", lambda s, a, n=n: pp(s, at(R[s][a]["log"], 0, n)))
    budget = {s: [row[4] for row in R[s]["P0"]["log"] if row[0] <= 1000][-1] for s in seeds}
    table("LB at P0's LP iterations at 1,000 nodes", lambda s, a: pp(s, at(R[s][a]["log"], 4, budget[s])))

    print("\n== Attribution at 120 s (P4 − other; wins/losses) ==")
    for b in ("P3", "P5", "P2"):
        d = prim["P4"] - prim[b]
        print(f"  P4 − {b}: {d.mean():+.3f} ({int((d > 0).sum())}/{int((d < 0).sum())}) -> "
              f"{'pass' if d.mean() > 0 and (d > 0).sum() >= 8 else 'fail'}")
    d = prim["P2"] - prim["P0"]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"\n== Practical rule: P2 − P0 at 120 s {d.mean():+.3f}, {int((d > 0).sum())}/10, p {p:.3f} -> "
          f"{'PASS' if d.mean() > 0 and (d > 0).sum() >= 7 and p < 0.05 else 'fail'}")
    print("\n== Fidelity at 1,000 nodes: share of full v3's gain over hybrid ==")
    g = nodes[1000]["P1"] - nodes[1000]["P0"]
    for a in ("P2", "P3", "P4", "P5"):
        print(f"  {a} {LAB[a]:22s} {(nodes[1000][a] - nodes[1000]['P0']).mean() / g.mean():+.2f}  (full v3 gain {g.mean():+.3f} pp)")
    print("\n== Cost ==")
    for a in ARMS:
        rs = [R[s][a] for s in seeds]
        n120 = np.mean([at([[r[5], r[0]] + r[2:] for r in x["log"]], 0, T) for x in rs])
        print(f"  {a} {LAB[a]:22s} nodes in 120 s {n120:6.0f} | wall(2000 nodes) {np.mean([x['wall'] for x in rs]):6.0f} s | "
              f"encoder calls {np.mean([x['encoder_calls'] for x in rs]):6.0f} ({np.mean([x['encode_time'] for x in rs]):5.0f} s) | "
              f"propagation {1000*np.mean([x['prop_time']/max(x['prop_calls'],1) for x in rs]):5.1f} ms/deep node | "
              f"peak RSS {np.mean([x['peak_rss_mb'] for x in rs]):5.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
