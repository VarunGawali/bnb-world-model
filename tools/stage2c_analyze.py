"""
Stage 2C analysis (results/latent_corr/stage2c_preregistration.md): does
two-step planning improve proof progress beyond changing how the two immediate
directional gains are aggregated?

python tools/stage2c_analyze.py results/latent_corr/stage2c_medium.jsonl \
    --ref results/latent_corr/stage2c_medium_ref.jsonl
Log rows: [nodes, lb, ub, open, ordinary lp_iters, t].
"""
import argparse, json
from collections import defaultdict

import numpy as np

from tools.stage1_analyze import at_node, at_iters

ARMS = ["A3", "C2SB3", "C2SUM3", "C2OFF3", "C2ADD3", "C2EX2"]
IMMEDIATE = ["C2SB3", "C2SUM3", "C2OFF3"]
PLANNERS = ["C2ADD3", "C2EX2"]
NODES = [250, 500, 1000, 2000]
PRIMARY = 1000
BAR = 0.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    R = defaultdict(dict)
    for r in map(json.loads, open(a.jsonl)):
        R[r["seed"]][r["arm"]] = r
    REF = {r["seed"]: r for r in map(json.loads, open(a.ref))} if a.ref else {}
    arms = [x for x in ARMS if any(x in R[s] for s in R)]
    seeds = sorted(s for s in R if all(x in R[s] for x in arms))
    n = len(seeds)
    print(f"instances {seeds} (n = {n}); arms {arms}; missing runs: "
          f"{sorted((s, x) for s in R for x in arms if x not in R[s])}")
    shas = {s: {R[s][x]['sha'] for x in arms} | ({REF[s]['sha']} if s in REF else set()) for s in seeds}
    print("instance hash mismatches:", [s for s in seeds if len(shas[s]) != 1] or "none")
    print("thread violations:", [(s, x) for s in seeds for x in arms if R[s][x].get("thread_violations")] or "none",
          "| basis modes", sorted({R[s][x].get("basis_mode") for s in seeds for x in arms}))
    bad = [(s, x) for s in seeds for x in arms if R[s][x]["obj"] is not None and R[s][x]["bound"] > R[s][x]["obj"] + 1e-6]
    print("certification (LB <= incumbent):", bad or "ok", "| statuses",
          sorted({R[s][x]["status"] for s in seeds for x in arms}))
    print("unresolved probes / fallbacks:",
          {x: [int(R[s][x].get("rerank", {}).get(k, 0)) for k in ("spec_unresolved", "rerank_fallback", "c2_ex2_fallback")
               for s in seeds] for x in arms if x != "A3"})

    L0 = {s: R[s]["A3"]["log"][0][1] for s in seeds}
    US = {s: min([R[s][x]["obj"] for x in arms if R[s][x]["obj"] is not None]
                 + ([REF[s]["obj"]] if s in REF and REF[s]["obj"] is not None else [])) for s in seeds}
    print("root LP agrees across arms:", all(abs(R[s][x]["log"][0][1] - L0[s]) < 1e-6 for s in seeds for x in arms))
    gc = lambda s, lb: 100 * (lb - L0[s]) / (US[s] - L0[s])

    def fmt(name, V, refs):
        out = f"  {name:7s} {np.mean([V[name][s] for s in seeds]):8.3f}"
        for ref in refs:
            if ref == name or ref not in V:
                continue
            d = np.array([V[name][s] - V[ref][s] for s in seeds])
            out += f" | vs {ref:6s} {d.mean():+7.3f} ({(d > 0).sum()}/{(d < 0).sum()})"
        return out

    V = {}
    for nn in NODES:
        V[nn] = {x: {s: gc(s, at_node(R[s][x]["log"], nn)[1]) for s in seeds} for x in arms}
        print(f"\n== LB @ {nn} nodes (% gap closed) ==")
        for x in arms:
            print(fmt(x, V[nn], ("A3", "C2SB3")))
    W = {s: at_node(R[s]["A3"]["log"], PRIMARY)[4] for s in seeds}
    VW = {x: {s: gc(s, at_iters(R[s][x]["log"], W[s])[1]) for s in seeds} for x in arms}
    print(f"\n== LB at matched ordinary LP work (W = A-3's ordinary iterations at {PRIMARY} nodes) ==")
    for x in arms:
        print(fmt(x, VW, ("A3", "C2SB3")), "| nodes", [at_iters(R[s][x]["log"], W[s])[0] for s in seeds])

    print("\n== work and time (mean over instances, end of run) ==")
    print(f"  {'arm':7s} {'nodes':>6s} {'ord LP':>7s} {'ord iters':>10s} {'spec LP':>8s} {'spec iters':>11s}"
          f" {'spec s':>7s} {'wall s':>7s} {'spec LP/node':>12s} {'changed':>8s}")
    for x in arms:
        g = lambda k: np.mean([R[s][x].get("rerank", {}).get(k, 0) for s in seeds])
        print(f"  {x:7s} {np.mean([R[s][x]['nodes'] for s in seeds]):6.0f} {g('lp_count_total'):7.0f}"
              f" {g('lp_iters_total'):10.0f} {g('spec_lp'):8.0f} {g('spec_iters'):11.0f} {g('spec_time'):7.1f}"
              f" {np.mean([R[s][x]['wall'] for s in seeds]):7.1f} {g('spec_lp') / max(g('rerank_nodes'), 1):12.1f}"
              f" {g('rerank_changed') / max(g('rerank_nodes'), 1):8.1%}")
    print("  wall @ nodes (s):", {x: [round(float(np.mean([at_node(R[s][x]['log'], nn)[5] for s in seeds])), 1)
                                      for nn in NODES] for x in arms})

    print(f"\n== pre-registered decision (primary: LB @ {PRIMARY} nodes; bar +{BAR} pts, >= 3/{n} instances, "
          f"and > 0 on >= 3/{n} at matched ordinary LP work) ==")
    P = V[PRIMARY]
    mean = lambda x, D=P: float(np.mean([D[x][s] for s in seeds]))

    def passes(x, ref):
        d = np.array([P[x][s] - P[ref][s] for s in seeds])
        dw = np.array([VW[x][s] - VW[ref][s] for s in seeds])
        ok = d.mean() >= BAR and (d > 0).sum() >= 3 and dw.mean() > 0 and (dw > 0).sum() >= 3
        print(f"  {x} vs {ref}: Δ {d.mean():+.3f} ({(d > 0).sum()}/{n}) [{', '.join(f'{v:+.2f}' for v in d)}]; "
              f"matched work Δ {dw.mean():+.3f} ({(dw > 0).sum()}/{n}) → {'PASS' if ok else 'FAIL'}")
        return ok, d.mean()

    imm = [x for x in IMMEDIATE if x in arms]
    strongest = max(imm, key=mean)
    print(f"  strongest immediate-gain control @ {PRIMARY}: {strongest} ({mean(strongest):.3f})")
    plan_ok = {x: passes(x, strongest) for x in PLANNERS if x in arms}
    agg_ok = {x: passes(x, "C2SB3") for x in ("C2SUM3", "C2OFF3") if x in arms}
    win_plan = [x for x, (ok, _) in plan_ok.items() if ok]
    win_agg = [x for x, (ok, _) in agg_ok.items() if ok]
    if win_plan:
        w = max(win_plan, key=mean)
    elif win_agg:
        w = max(win_agg, key=mean)
    else:
        w = "C2SB3"
    table = {"C2SUM3": "learn directional LP responses; investigate broader planning queries",
             "C2OFF3": "investigate state-dependent aggregation of predicted responses",
             "C2ADD3": "learn directional gains with an additive planning controller",
             "C2EX2": "prioritise learned interaction dynamics and reusable successor states",
             "C2SB3": "efficient one-step counterfactual prediction and alternative planning objectives"}
    print(f"  outcome: {w} → {table[w]}")
    print("  (screen, n = 4: needs independent confirmation; wall time is not part of the decision)")


if __name__ == "__main__":
    main()
