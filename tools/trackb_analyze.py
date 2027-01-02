"""Analyse the Track B medium pilot against its pre-registration.

Usage: python tools/trackb_analyze.py results/trackb_pilot/medium_dev.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

CHECKPOINTS = [100, 250, 500, 1000, 2000]
BASE = "tbm_v3"
RAND = ("tbm_rtop5a", "tbm_rtop5b")


def lb_at(trace, n):
    """Lower bound at the last trace point with nodes <= n."""
    best = trace[0][3]
    for t, nodes, ub, lb, op in trace:
        if nodes <= n:
            best = lb
        else:
            break
    return best


def auc(trace, lb_root, ub_init, n_max=2000):
    """Mean normalised dual progress over nodes 0..n_max (step function)."""
    grid = np.arange(0, n_max + 1, 10)
    vals = [(lb_at(trace, n) - lb_root) / (ub_init - lb_root) for n in grid]
    return float(np.mean(vals))


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(path):
    recs = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        if r.get("error"):
            print("ERROR row", r["row"], r["seed"], r["error"][:100])
            continue
        recs[r["row"]][r["seed"]] = r

    seeds = sorted(recs[BASE])
    feats = defaultdict(dict)
    for row, by in recs.items():
        for s, r in by.items():
            tr = r["trace"]
            lb_root, ub_init = tr[0][3], tr[0][2]
            d = r["diagnostics"]
            f = {
                "lb_root": lb_root, "ub_init": ub_init,
                "lb_final": r["bound"], "obj": r["obj"], "gap": r["gap"],
                "open": tr[-1][4], "wall": r["wall_time"],
                "auc": auc(tr + [[r["wall_time"], r["nodes"], r["obj"], r["bound"], 0]],
                           lb_root, ub_init),
                "lp_solves": d.get("lp_count_total", r.get("lp_solves")),
                "lp_iters": d.get("lp_iters_total", 0),
                "spec_lp": d.get("spec_lp", 0), "spec_iters": d.get("spec_iters", 0),
                "spec_unres": d.get("spec_unresolved", 0),
                "rr_nodes": d.get("rerank_nodes", 0),
                "rr_changed": d.get("rerank_changed", 0),
                "rr_fallback": d.get("rerank_fallback", 0),
            }
            for n in CHECKPOINTS[:-1]:
                f[f"lb{n}"] = lb_at(tr, n)
            f["lb2000"] = r["bound"]
            feats[row][s] = f

    # identical starting incumbents / root bounds
    for row in feats:
        for s in feats[row]:
            for k in ("ub_init", "lb_root"):
                if abs(feats[row][s][k] - feats[BASE][s][k]) > 1e-6:
                    print(f"WARNING {k} differs: {row} seed {s}")

    # random control = mean of the two random seeds per instance
    if all(r in feats for r in RAND):
        feats["rand_mean"] = {
            s: {k: np.mean([feats[r][s][k] for r in RAND]) for k in feats[RAND[0]][s]}
            for s in seeds if all(s in feats[r] for r in RAND)}

    order = [r for r in ["tbm_v3", "rand_mean", "tbm_rtop5a", "tbm_rtop5b", "tbm_sb",
                         "tbm_sbmin", "tbm_2step", "tbm_lds", "tbm_2prod"] if r in feats]

    print(f"n instances = {len(seeds)}\n")
    print("== Primary: LB after 2000 nodes vs v3 ==")
    print(f"{'arm':12s} {'n':>3s} {'mean dLB':>9s} {'rel.closure% [95% CI]':>28s} {'W/L':>6s} {'p':>7s}")
    for row in order:
        if row == BASE:
            continue
        ss = [s for s in seeds if s in feats[row]]
        d = np.array([feats[row][s]["lb2000"] - feats[BASE][s]["lb2000"] for s in ss])
        rel = np.array([(feats[row][s]["lb2000"] - feats[BASE][s]["lb2000"]) /
                        (feats[BASE][s]["lb2000"] - feats[BASE][s]["lb_root"]) * 100 for s in ss])
        lo, hi = boot_ci(rel)
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(f"{row:12s} {len(ss):3d} {d.mean():+9.4f} {rel.mean():+8.2f}% [{lo:+6.2f}, {hi:+6.2f}] "
              f"{int((d > 0).sum()):2d}/{int((d < 0).sum()):<2d} {p:7.3f}")

    print("\n== Secondary: means per arm ==")
    cols = ["auc", "lb100", "lb250", "lb500", "lb1000", "lb2000", "gap", "obj", "open",
            "lp_solves", "lp_iters", "spec_lp", "spec_iters", "spec_unres", "wall"]
    print(f"{'arm':12s} " + " ".join(f"{c:>9s}" for c in cols))
    for row in order:
        ss = [s for s in seeds if s in feats[row]]
        print(f"{row:12s} " + " ".join(
            f"{np.mean([feats[row][s][c] for s in ss]):9.4g}" for c in cols))

    print("\n== Decisions changed (shallow nodes) ==")
    for row in order:
        ss = [s for s in seeds if s in feats[row]]
        n = sum(feats[row][s]["rr_nodes"] for s in ss)
        c = sum(feats[row][s]["rr_changed"] for s in ss)
        fb = sum(feats[row][s]["rr_fallback"] for s in ss)
        if n:
            print(f"{row:12s} rerank nodes {n:.0f}, changed {c / n:.1%}, fallback {fb:.0f}")

    print("\n== AUC and LB checkpoints vs v3 (paired) ==")
    for metric in ["auc", "lb100", "lb250", "lb500", "lb1000"]:
        for row in order:
            if row == BASE:
                continue
            ss = [s for s in seeds if s in feats[row]]
            d = np.array([feats[row][s][metric] - feats[BASE][s][metric] for s in ss])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            print(f"{metric:7s} {row:12s} mean d {d.mean():+.4f}  W/L {int((d > 0).sum())}/"
                  f"{int((d < 0).sum())}  p {p:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
