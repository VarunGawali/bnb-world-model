"""Supplementary analysis for CPU test 3 Phase A (outside the pre-registered gate).

python tools/latent_prop_supp_analyze.py results/latent_prop/supp_medium.jsonl results/latent_prop/offline_medium.jsonl
"""
import json, sys, warnings
from collections import defaultdict

import numpy as np

warnings.filterwarnings("ignore")
ARMS = ["copy", "dyn", "dynz", "hRzP", "hPzR", "noise"]
KS = ["1", "2", "4", "8", "16"]
DEPTH_BINS = [(1, 3), (4, 6), (7, 10), (11, 15), (16, 999)]


def reg(sb, j):
    b = max(sb.values()); v = sb.get(str(j))
    return np.nan if v is None or b <= 0 else 1 - v / b


def auc(score, y):
    """P(score of a disagreement > score of an agreement); y = 1 for disagreement."""
    score, y = np.asarray(score), np.asarray(y)
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main(supp_path, off_path):
    S = {r["seed"]: r for r in map(json.loads, open(supp_path))}
    O = {r["seed"]: r for r in map(json.loads, open(off_path))}
    seeds = sorted(set(S) & set(O))
    print(f"instances {len(seeds)}")
    sbmap = {(s, x["node"]): x["sb"] for s in seeds for x in O[s]["rows"] if "sb" in x}
    rows = [(s, x) for s in seeds for x in S[s]["rows"]]
    deep = [(s, x) for s, x in rows if x["depth"] >= 7]

    # ---- A. margin
    print("\n== A. Fresh top-2 margin (logit gap / logit std), deep nodes, quartiles ==")
    mz = np.array([x["margin_z"] for _, x in deep])
    qs = np.quantile(mz, [0, .25, .5, .75, 1])
    for k in ("1", "4"):
        print(f" k={k}")
        for i in range(4):
            sel = [(s, x) for s, x in deep if qs[i] <= x["margin_z"] <= qs[i + 1] and k in x["k"]]
            sbs = [(s, x) for s, x in sel if (s, x["node"]) in sbmap]
            line = f"  margin q{i+1} [{qs[i]:.2f},{qs[i+1]:.2f}] n={len(sel)} (SB {len(sbs)}):"
            line += f" fresh reg {np.nanmean([reg(sbmap[(s, x['node'])], x['fresh']) for s, x in sbs]):.3f}"
            for a in ("copy", "dyn"):
                t1 = np.mean([x["k"][k][a]["top1"] for _, x in sel])
                rg = np.nanmean([reg(sbmap[(s, x["node"])], x["k"][k][a]["ch"]) for s, x in sbs])
                line += f" | {a} top1 {t1:.2f} reg {rg:.3f}"
            print(line)

    # ---- B. isolation
    print("\n== B. Global vs variable embedding isolation (deep nodes) ==")
    print("  k   arm   top1   logitErr  SBreg")
    for k in KS[:4]:
        sel = [(s, x) for s, x in deep if k in x["k"]]
        sbs = [(s, x) for s, x in sel if (s, x["node"]) in sbmap]
        fr = np.nanmean([reg(sbmap[(s, x["node"])], x["fresh"]) for s, x in sbs])
        print(f"  {k:3s} fresh  1.000  0         {fr:.3f}   (n={len(sel)}, SB {len(sbs)})")
        for a in ARMS:
            print(f"  {k:3s} {a:5s}  {np.mean([x['k'][k][a]['top1'] for _, x in sel]):.3f}  "
                  f"{np.mean([x['k'][k][a]['lerr'] for _, x in sel]):.4f}    "
                  f"{np.nanmean([reg(sbmap[(s, x['node'])], x['k'][k][a]['ch']) for s, x in sbs]):.3f}")

    # ---- C. which error predicts disagreement
    print("\n== C. AUC for predicting top-1 disagreement (all k, deep nodes, arms copy/dyn/noise) ==")
    L, Hm, Cz, Y = [], [], [], []
    for _, x in deep:
        for k, d in x["k"].items():
            for a in ("copy", "dyn", "noise"):
                L.append(d[a]["lerr"]); Hm.append(d[a]["hmse"]); Cz.append(1 - d[a]["cos_h"]); Y.append(1 - d[a]["top1"])
    print(f"  centred logit error {auc(L, Y):.3f} | h MSE {auc(Hm, Y):.3f} | 1 - cos(h) {auc(Cz, Y):.3f}")
    print("  arm means over deep nodes, k=1: " + " | ".join(
        f"{a}: hMSE {np.mean([x['k']['1'][a]['hmse'] for _, x in deep if '1' in x['k']]):.4f} "
        f"logitErr {np.mean([x['k']['1'][a]['lerr'] for _, x in deep if '1' in x['k']]):.4f}"
        for a in ("copy", "dyn", "noise")))

    # ---- D. depth strata
    print("\n== D. Top-1 agreement by actual depth (copy / dyn), all nodes ==")
    for k in KS[:4]:
        parts = []
        for lo, hi in DEPTH_BINS:
            sel = [x for _, x in rows if lo <= x["depth"] <= hi and k in x["k"]]
            if sel:
                parts.append(f"d{lo}-{hi if hi < 999 else '+'} n{len(sel)}: "
                             f"{np.mean([x['k'][k]['copy']['top1'] for x in sel]):.2f}/"
                             f"{np.mean([x['k'][k]['dyn']['top1'] for x in sel]):.2f}")
        print(f"  k={k}: " + " | ".join(parts))

    # ---- E. refresh cost on the actual trees
    E = 1000 * np.mean([O[s]["t_encode"] for s in seeds])
    ks = sorted(int(k) for k in O[seeds[0]]["t_lazy"])
    lz = [1000 * np.mean([O[s]["t_lazy"][str(k)] for s in seeds if str(k) in O[s]["t_lazy"]]) for k in ks]
    b1, b0 = np.polyfit(ks, lz, 1)
    lazy = lambda d: b0 + b1 * d
    fs = 1000 * np.nanmean([O[s]["t_full_step"] or np.nan for s in seeds])
    print(f"\n== E. Representation cost per processed node (Phase A timings, 4-worker load; actual full-v3 trees) ==")
    print(f"  encoder {E:.0f} ms; lazy(d) = {b0:.1f} + {b1:.2f}·d ms; full-V step {fs:.1f} ms")
    res = defaultdict(list)
    for s in seeds:
        tree = S[s]["tree"]
        par = {n: p for n, p, d in tree}; dep = {n: d for n, p, d in tree}
        N = len(tree)
        for name, K in [("refresh-2", 2), ("refresh-4", 4), ("refresh-8", 8), ("refresh-16", 16),
                        ("anchor-6 lazy", None)]:
            dist, enc, cost = {}, 0, 0.0
            for n, p, d in tree:            # processing order: parents come first
                if d <= 6:
                    dist[n] = 0; enc += 1; cost += E
                    continue
                dd = dist.get(p, 0) + 1
                if K is not None and dd >= K:
                    dist[n] = 0; enc += 1; cost += E
                else:
                    dist[n] = dd; cost += lazy(dd)
            res[name].append((enc / N, cost / N))
        shallow = sum(d <= 6 for _, _, d in tree)
        res["hybrid"].append((shallow / N, shallow * E / N))
        res["full v3"].append((1.0, E))
        res["anchor-6 incremental"].append((shallow / N, (shallow * E + (N - shallow) * fs) / N))
    base = np.mean([c for _, c in res["hybrid"]])
    print(f"  {'scheme':22s} enc/node  ms/node  extra vs hybrid")
    for name in ["hybrid", "full v3", "refresh-2", "refresh-4", "refresh-8", "refresh-16",
                 "anchor-6 lazy", "anchor-6 incremental"]:
        e = np.mean([a for a, _ in res[name]]); c = np.mean([b for _, b in res[name]])
        print(f"  {name:22s} {e:.3f}     {c:6.1f}   {c - base:+6.1f}")
    print("  budget (rough): full v3's +1.16 pp ≈ hybrid running 30–35% longer ≈ 0.3 × hybrid wall/node;"
          " under 4-worker load hybrid = 87 ms/node → ≈ 26–30 ms; × encoder single/load ratio "
          f"({E:.0f}/365) ≈ {0.3 * 87 * E / 365:.0f}–{0.35 * 87 * E / 365:.0f} ms/node at these timings for f = 1.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
