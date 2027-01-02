"""
E3 report (docs/research/e3-bd-preregistration.md).

    PYTHONPATH=. python tools/e3_report.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.stage1_analyze import at_node, at_iters

ARMS = ("none", "full", "hind", "viol", "eff", "effpar", "rand")
E31 = ("none", "effpar", "effpar_hidden", "hind", "hind_hidden")


def diag_off(r, t):
    """E3.1: diagnostic visible-encoding time spent before solver time t (subtracted from the hidden arm's clock)."""
    return sum(e["dt"] for e in (r.get("e31") or []) if e["t_rel"] < t)


def lb_at_time_adj(r, T, offset):
    best = None
    for row in r["log"]:
        if row[5] - diag_off(r, row[5]) + offset <= T and row[1] is not None:
            best = row[1]
    return best if best is not None else r["log"][0][1]


def lb_at_time(log, T, offset=0.0):
    best = None
    for row in log:
        if row[5] + offset <= T and row[1] is not None:
            best = row[1]
    return best if best is not None else log[0][1]


def main():
    R = defaultdict(dict)
    for r in map(json.loads, open("results/interventions/e3.jsonl")):
        R[(r["tier"], r["seed"])][r["e3_arm"]] = r
    P_ = {(p["tier"], p["seed"]): p for p in map(json.loads, open("results/interventions/e3_prep.jsonl"))}
    CG = {(p["tier"], p["seed"]): p for p in map(json.loads, open("results/interventions/cg_headroom.jsonl"))}
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("E3 — root parity cuts in A-3 + diving (development screen, n = 5 per tier). Gap closed % of (U − L0).\n")
    for tier in ("medium", "hard"):
        keys = sorted(k for k in R if k[0] == tier and all(a in R[k] for a in ARMS))
        if not keys:
            continue
        nl = 2000 if tier == "medium" else 1000
        checkpoints = [250, 500, 1000] + ([2000] if tier == "medium" else [])
        P(f"== {tier}: {len(keys)} instances, node limit {nl} ==")
        G = {}
        for k in keys:
            p = P_[k]; L0 = p["L0"]
            objs = [R[k][a]["obj"] for a in ARMS if R[k][a]["obj"] is not None] + ([CG[k]["U"]] if k in CG and CG[k]["U"] else [])
            U = min(objs)
            gc = lambda lb: 100 * (lb - L0) / (U - L0)
            W = at_node(R[k]["none"]["log"], 1000)[4]
            Teq = R[k]["none"]["log"][-1][5]
            G[k] = {}
            for a in ARMS:
                lg = R[k][a]["log"]
                off = p["gen_s"] if a != "none" else 0.0
                G[k][a] = dict(nodes={c: gc(at_node(lg, c)[1]) for c in checkpoints}, work=gc(at_iters(lg, W)[1]),
                               teq=gc(lb_at_time(lg, Teq, off)),
                               teq_charged=gc(lb_at_time(lg, Teq, off + (p["acq_s"] if a == "hind" else 0.0))),
                               wall=R[k][a]["wall"], lp_per_node=R[k][a]["lp_time"] / max(R[k][a]["nodes"], 1) * 1e3,
                               root=gc(p["rootlb"][a]), ncuts=len(np.load(f"checkpoints/e3/prep_{tier}_{k[1]}.npz")[f"set_{a}"]) if a != "none" else 0)
        P(f"  {'arm':7s} {'cuts':>5s} {'root':>6s} " + " ".join(f"{'@' + str(c):>8s}" for c in checkpoints) +
          f" {'matchLP':>8s} {'eqTime':>8s} {'wall s':>7s} {'LPms/node':>9s}")
        for a in ARMS:
            f = lambda g: np.mean([G[k][a][g] if not isinstance(g, tuple) else G[k][a][g[0]][g[1]] for k in keys])
            P(f"  {a:7s} {np.mean([G[k][a]['ncuts'] for k in keys]):5.0f} {f('root'):6.3f} " +
              " ".join(f"{np.mean([G[k][a]['nodes'][c] for k in keys]):8.3f}" for c in checkpoints) +
              f" {f('work'):8.3f} {f('teq'):8.3f} {f('wall'):7.1f} {f('lp_per_node'):9.2f}")
        P("  Δ vs none (mean; instances better/worse):")
        screen = {}
        for a in ARMS[1:]:
            d1 = np.array([G[k][a]["nodes"][1000] - G[k]["none"]["nodes"][1000] for k in keys])
            dw = np.array([G[k][a]["work"] - G[k]["none"]["work"] for k in keys])
            dt = np.array([G[k][a]["teq"] - G[k]["none"]["teq"] for k in keys])
            dtc = np.array([G[k][a]["teq_charged"] - G[k]["none"]["teq_charged"] for k in keys])
            fx = d1.mean() > 0 and (d1 > 0).sum() >= 4; eq = dt.mean() > 0 and (dt > 0).sum() >= 4
            screen[a] = (fx, eq)
            P(f"    {a:7s} @1000 {d1.mean():+7.3f} ({(d1 > 0).sum()}/{(d1 < 0).sum()})  matchLP {dw.mean():+7.3f} ({(dw > 0).sum()}/{(dw < 0).sum()})  "
              f"eqTime {dt.mean():+7.3f} ({(dt > 0).sum()}/{(dt < 0).sum()})" + (f"  eqTime charged {dtc.mean():+7.3f}" if a == "hind" else "") +
              f"  -> fixed-node {'PASS' if fx else 'fail'}, equal-time {'PASS' if eq else 'fail'}")
        P("")
    # ---------------- E3.1 encoder isolation
    P("\n######## E3.1 — encoder isolation (hidden arms: LP gets cuts, encoder does not) ########")
    for tier in ("medium", "hard"):
        keys = sorted(k for k in R if k[0] == tier and all(a in R[k] for a in E31))
        if not keys:
            continue
        cps = [250, 500, 1000] + ([2000] if tier == "medium" else [])
        P(f"== {tier}: {len(keys)} instances ==")
        G = {}
        for k in keys:
            p = P_[k]; L0 = p["L0"]
            objs = [R[k][a]["obj"] for a in R[k] if R[k][a]["obj"] is not None] + ([CG[k]["U"]] if k in CG and CG[k]["U"] else [])
            U = min(objs); gc = lambda lb: 100 * (lb - L0) / (U - L0)
            Teq = R[k]["none"]["log"][-1][5]
            G[k] = {a: dict(nodes={c: gc(at_node(R[k][a]["log"], c)[1]) for c in cps},
                            teq=gc(lb_at_time_adj(R[k][a], Teq, p["gen_s"] if a != "none" else 0.0)),
                            enc=R[k][a]["encode_time"] - R[k][a]["prof"].get("e31_diag", 0.0), lp=R[k][a]["lp_time"]) for a in E31}
        P(f"  {'arm':14s} " + " ".join(f"{'@' + str(c):>8s}" for c in cps) + f" {'eqTime':>8s} {'enc s':>6s} {'LP s':>6s}")
        for a in E31:
            P(f"  {a:14s} " + " ".join(f"{np.mean([G[k][a]['nodes'][c] for k in keys]):8.3f}" for c in cps) +
              f" {np.mean([G[k][a]['teq'] for k in keys]):8.3f} {np.mean([G[k][a]['enc'] for k in keys]):6.1f} {np.mean([G[k][a]['lp'] for k in keys]):6.1f}")
        for a in E31[1:]:
            d1 = np.array([G[k][a]["nodes"][1000] - G[k]["none"]["nodes"][1000] for k in keys])
            dt = np.array([G[k][a]["teq"] - G[k]["none"]["teq"] for k in keys])
            P(f"    {a:14s} vs none: @1000 {d1.mean():+7.3f} ({(d1 > 0).sum()}/{(d1 < 0).sum()})  eqTime {dt.mean():+7.3f} ({(dt > 0).sum()}/{(dt < 0).sum()})")
        for a in ("effpar_hidden", "hind_hidden"):
            E = [e for k in keys for e in (R[k][a].get("e31") or [])]
            if E:
                P(f"    {a}: encoder calls {len(E)}; visible vs hidden on identical LP states: cos z {np.mean([e['cos_z'] for e in E]):.3f}, "
                  f"cos h {np.mean([e['cos_h'] for e in E]):.3f}, policy top-1 agreement {np.mean([e['agree'] for e in E if 'agree' in e]):.3f}, "
                  f"max |Δlogit| {np.mean([e['dlogit'] for e in E if 'dlogit' in e]):.2f}")
    Path("results/interventions/e3_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
