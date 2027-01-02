"""
Stage 3E Step 2 analysis (docs/research/stage3a-plan.md §20; gates frozen before fresh instances).

    PYTHONPATH=. python tools/stage3e_step2_analyze.py results/stage3/stage3e_step2.jsonl

Log rows: [nodes, lb, ub, open, ordinary lp_iters, t].
"""
import argparse, json
from collections import defaultdict

import numpy as np

from tools.stage1_analyze import at_node, at_iters

ARMS = ["A3", "S3E_C", "S3E_G", "C2SB3"]
LEARNED = ["S3E_C", "S3E_G"]
NODES = [250, 500, 1000, 2000]
PRIMARY, BAR, WINS = 1000, 0.35, 6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jsonl"); a = ap.parse_args()
    R = defaultdict(dict)
    for r in map(json.loads, open(a.jsonl)):
        R[r["seed"]][r["arm"]] = r
    seeds = sorted(s for s in R if all(x in R[s] for x in ARMS))
    n = len(seeds)
    print(f"instances {seeds} (n = {n}); missing: {sorted((s, x) for s in R for x in ARMS if x not in R[s])}")
    print("hash mismatches:", [s for s in seeds if len({R[s][x]['sha'] for x in ARMS}) != 1] or "none",
          "| thread violations:", [(s, x) for s in seeds for x in ARMS if R[s][x].get("thread_violations")] or "none")
    bad = [(s, x) for s in seeds for x in ARMS if R[s][x]["obj"] is not None and R[s][x]["bound"] > R[s][x]["obj"] + 1e-6]
    print("certification (LB <= incumbent):", bad or "ok", "| statuses", sorted({R[s][x]["status"] for s in seeds for x in ARMS}))
    L0 = {s: R[s]["A3"]["log"][0][1] for s in seeds}
    US = {s: min(R[s][x]["obj"] for x in ARMS if R[s][x]["obj"] is not None) for s in seeds}
    print("root LP agrees across arms:", all(abs(R[s][x]["log"][0][1] - L0[s]) < 1e-6 for s in seeds for x in ARMS))
    gc = lambda s, lb: 100 * (lb - L0[s]) / (US[s] - L0[s])

    def row(name, V, refs=("A3", "S3E_C", "C2SB3")):
        out = f"  {name:6s} {np.mean([V[name][s] for s in seeds]):8.3f}"
        for ref in refs:
            if ref != name:
                d = np.array([V[name][s] - V[ref][s] for s in seeds])
                out += f" | vs {ref:6s} {d.mean():+7.3f} ({(d > 0).sum()}/{(d < 0).sum()})"
        return out

    V = {}
    for nn in NODES:
        V[nn] = {x: {s: gc(s, at_node(R[s][x]["log"], nn)[1]) for s in seeds} for x in ARMS}
        print(f"\n== LB @ {nn} nodes (% gap closed) ==")
        for x in ARMS:
            print(row(x, V[nn]))
    W = {s: at_node(R[s]["A3"]["log"], PRIMARY)[4] for s in seeds}
    VW = {x: {s: gc(s, at_iters(R[s][x]["log"], W[s])[1]) for s in seeds} for x in ARMS}
    print(f"\n== LB at matched ordinary LP work (A-3's ordinary iterations at {PRIMARY} nodes) ==")
    for x in ARMS:
        print(row(x, VW), "| nodes", [at_iters(R[s][x]["log"], W[s])[0] for s in seeds])

    print("\n== overhead and work (mean over instances) ==")
    ov = {}
    for x in ARMS:
        g = lambda k: np.array([R[s][x].get("rerank", {}).get(k, 0.0) for s in seeds], float)
        nodes_r = g("rerank_nodes")
        per = (g("rerank_time") - g("s3e_cache_time")) / np.maximum(nodes_r, 1) * 1e3
        ov[x] = per
        print(f"  {x:6s} nodes {np.mean([R[s][x]['nodes'] for s in seeds]):6.0f}  wall {np.mean([R[s][x]['wall'] for s in seeds]):7.1f}s  "
              f"ord iters {g('lp_iters_total').mean():9.0f}  spec LP {g('spec_lp').mean():7.0f}  "
              f"override {g('rerank_changed').sum() / max(nodes_r.sum(), 1):6.1%}  "
              + (f"per-deep-node overhead {per.mean():.3f} ms (max inst {per.max():.3f}); cache build {1e3 * g('s3e_cache_time').mean():.1f} ms"
                 if x in LEARNED else ""))
    print("  wall @ nodes (s):", {x: [round(float(np.mean([at_node(R[s][x]['log'], nn)[5] for s in seeds])), 1) for nn in NODES] for x in ARMS})

    print(f"\n== pre-registered gates vs A3 (Δ @ {PRIMARY} >= +{BAR}, > 0 on >= {WINS}/{n}, matched-work mean > 0, overhead) ==")
    res = {}
    for x in LEARNED:
        d = np.array([V[PRIMARY][x][s] - V[PRIMARY]["A3"][s] for s in seeds])
        dw = np.array([VW[x][s] - VW["A3"][s] for s in seeds])
        o = ov[x].mean()
        okO = o <= 0.5 or (o <= 1.0 and d.mean() >= BAR)
        ok = d.mean() >= BAR and (d > 0).sum() >= WINS and dw.mean() > 0 and okO
        res[x] = ok
        print(f"  {x}: Δ {d.mean():+.3f} ({(d > 0).sum()}/{n}) [{', '.join(f'{v:+.2f}' for v in d)}]; matched work Δ {dw.mean():+.3f} "
              f"({(dw > 0).sum()}/{n}); overhead {o:.3f} ms ({'ok' if okO else 'over budget'}) → {'PASS' if ok else 'FAIL'}")
    d = np.array([V[PRIMARY]["S3E_G"][s] - V[PRIMARY]["S3E_C"][s] for s in seeds])
    dw = np.array([VW["S3E_G"][s] - VW["S3E_C"][s] for s in seeds])
    print(f"\n== G vs C (reported separately; does not overturn the failed offline attribution) ==")
    print(f"  S3E_G − S3E_C @ {PRIMARY}: {d.mean():+.3f} ({(d > 0).sum()}/{(d < 0).sum()}); matched work {dw.mean():+.3f} ({(dw > 0).sum()}/{(dw < 0).sum()})")
    sb = np.array([V[PRIMARY]["C2SB3"][s] - V[PRIMARY]["A3"][s] for s in seeds])
    print(f"  headroom: C2SB3 − A3 @ {PRIMARY}: {sb.mean():+.3f} ({(sb > 0).sum()}/{n}); learned share: "
          + ", ".join(f"{x} {100 * np.mean([V[PRIMARY][x][s] - V[PRIMARY]['A3'][s] for s in seeds]) / sb.mean():.0f}%" for x in LEARNED))
    print("  (development screen, n = 8; equal-wall-time confirmation is separate)")


if __name__ == "__main__":
    main()
