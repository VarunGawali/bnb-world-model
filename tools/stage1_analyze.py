"""
Stage 1 analysis (results/latent_corr/stage1_preregistration.md): exact SB
reranking of A-3's top-k vs A-3 and random top-k controls, by node count and at
matched ordinary LP work. Log rows: [nodes, lb, ub, open, ordinary lp_iters, t].

python tools/stage1_analyze.py results/latent_corr/stage1_medium.jsonl \
    --ref results/latent_corr/stage1_medium_ref.jsonl
"""
import argparse, json
from collections import defaultdict

import numpy as np

ARMS = ["A3", "A3r3", "A3r5", "A3sb3", "A3sb5"]
NODES = [250, 500, 1000, 2000]
CTRL = {"A3sb3": "A3r3", "A3sb5": "A3r5"}


def at_node(log, n):
    """LB / ordinary iterations / time at the last logged row with nodes <= n."""
    row = None
    for r in log:
        if r[0] > n:
            break
        row = r
    return row


def at_iters(log, w):
    row = None
    for r in log:
        if r[4] > w:
            break
        row = r
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    R = defaultdict(dict)
    for r in map(json.loads, open(a.jsonl)):
        R[r["seed"]][r["arm"]] = r
    REF = {}
    if a.ref:
        for r in map(json.loads, open(a.ref)):
            REF[r["seed"]] = r
    seeds = sorted(s for s in R if all(x in R[s] for x in ARMS))
    print(f"instances {seeds} (n = {len(seeds)}); missing runs: "
          f"{sorted((s, x) for s in R for x in ARMS if x not in R[s])}")
    shas = {s: {R[s][x]['sha'] for x in ARMS} | ({REF[s]['sha']} if s in REF else set()) for s in seeds}
    print("instance hash mismatches:", [s for s in seeds if len(shas[s]) != 1] or "none")
    viol = [(s, x) for s in seeds for x in ARMS if R[s][x].get("thread_violations")]
    print("thread violations:", viol or "none", "| basis modes",
          sorted({R[s][x].get("basis_mode") for s in seeds for x in ARMS}))
    bad = [(s, x) for s in seeds for x in ARMS
           if R[s][x]["obj"] is not None and R[s][x]["bound"] > R[s][x]["obj"] + 1e-6]
    print("certification (LB <= incumbent):", bad or "ok", "| statuses",
          sorted({R[s][x]["status"] for s in seeds for x in ARMS}))

    L0 = {s: R[s]["A3"]["log"][0][1] for s in seeds}
    US = {}
    for s in seeds:
        objs = [R[s][x]["obj"] for x in ARMS if R[s][x]["obj"] is not None]
        if s in REF and REF[s]["obj"] is not None:
            objs.append(REF[s]["obj"])
        US[s] = min(objs)
    print("root LP agrees across arms:",
          all(abs(R[s][x]["log"][0][1] - L0[s]) < 1e-6 for s in seeds for x in ARMS))
    print("U* source:", {s: ("ref" if s in REF and REF[s]["obj"] == US[s] else "arm") for s in seeds})
    gc = lambda s, lb: 100 * (lb - L0[s]) / (US[s] - L0[s])

    def line(name, V, base=None, ctrl=None):
        out = f"  {name:7s} {np.mean([V[s] for s in seeds]):8.3f}"
        for ref in (base, ctrl):
            if ref is None:
                continue
            d = np.array([V[s] - VALS[ref][s] for s in seeds])
            out += f" | vs {ref:5s} {d.mean():+7.3f} ({(d > 0).sum()}/{(d < 0).sum()}) [{', '.join(f'{x:+.2f}' for x in d)}]"
        return out

    GATE = {x: {} for x in CTRL}
    for n in NODES:
        VALS = {x: {s: gc(s, at_node(R[s][x]["log"], n)[1]) for s in seeds} for x in ARMS}
        print(f"\n== LB @ {n} nodes (% gap closed) ==")
        for x in ARMS:
            print(line(x, VALS[x], None if x == "A3" else "A3", CTRL.get(x)))
        if n == 1000:
            for x in CTRL:
                GATE[x]["dA3"] = np.array([VALS[x][s] - VALS["A3"][s] for s in seeds])
                GATE[x]["dctl"] = np.array([VALS[x][s] - VALS[CTRL[x]][s] for s in seeds])

    W = {s: at_node(R[s]["A3"]["log"], 1000)[4] for s in seeds}
    VALS = {x: {s: gc(s, at_iters(R[s][x]["log"], W[s])[1]) for s in seeds} for x in ARMS}
    NN = {x: {s: at_iters(R[s][x]["log"], W[s])[0] for s in seeds} for x in ARMS}
    print("\n== LB at matched ordinary LP work (W = A-3's iterations at 1,000 nodes) ==")
    print("  W per instance:", W)
    for x in ARMS:
        print(line(x, VALS[x], None if x == "A3" else "A3", CTRL.get(x)),
              "| nodes", [NN[x][s] for s in seeds])
    for x in CTRL:
        GATE[x]["dW"] = np.array([VALS[x][s] - VALS["A3"][s] for s in seeds])

    print("\n== work and time (mean over instances, at the end of the run) ==")
    print(f"  {'arm':7s} {'nodes':>6s} {'ord LP':>7s} {'ord iters':>10s} {'spec LP':>8s} {'spec iters':>11s}"
          f" {'spec s':>7s} {'wall s':>7s} {'changed':>8s}")
    for x in ARMS:
        g = lambda k, d="rerank": np.mean([R[s][x].get(d, {}).get(k, 0) for s in seeds])
        print(f"  {x:7s} {np.mean([R[s][x]['nodes'] for s in seeds]):6.0f} {g('lp_count_total'):7.0f}"
              f" {g('lp_iters_total'):10.0f} {g('spec_lp'):8.0f} {g('spec_iters'):11.0f} {g('spec_time'):7.1f}"
              f" {np.mean([R[s][x]['wall'] for s in seeds]):7.1f}"
              f" {g('rerank_changed') / max(g('rerank_nodes'), 1):8.1%}")
    print("  wall @ nodes:", {x: [round(float(np.mean([at_node(R[s][x]['log'], n)[5] for s in seeds])), 1)
                                  for n in NODES] for x in ARMS})

    print("\n== pre-registered gate (all four must hold) ==")
    for x in CTRL:
        g = GATE[x]
        c = [g["dA3"].mean() >= 0.5, (g["dA3"] > 0).sum() >= 3,
             g["dW"].mean() > 0 and (g["dW"] > 0).sum() >= 3,
             g["dctl"].mean() > 0 and (g["dctl"] > 0).sum() >= 3]
        print(f"  {x}: (1) Δ vs A3 @1000 {g['dA3'].mean():+.3f} ≥ 0.5 {c[0]} | "
              f"(2) {(g['dA3'] > 0).sum()}/{len(seeds)} > 0 {c[1]} | "
              f"(3) matched LP work {g['dW'].mean():+.3f} ({(g['dW'] > 0).sum()}/{len(seeds)}) {c[2]} | "
              f"(4) vs {CTRL[x]} {g['dctl'].mean():+.3f} ({(g['dctl'] > 0).sum()}/{len(seeds)}) {c[3]} "
              f"→ {'PASS' if all(c) else 'FAIL'}")


if __name__ == "__main__":
    main()
