"""Analyse CPU test 5b (controlled rerun; solver_preregistration.md addendum).

python tools/latent_prop_solver_controlled_analyze.py results/latent_corr/solver_medium_controlled.jsonl \
    results/latent_corr/solver_medium.jsonl
"""
import json, sys, warnings

import numpy as np
from scipy.stats import wilcoxon

from tools.latent_prop_solver_analyze import LAB, at, auc

warnings.filterwarnings("ignore")
ARMS = ["P0", "P2", "P3", "P4", "P5"]
T = 120.0


def load(path):
    R = {}
    for l in open(path):
        r = json.loads(l); R.setdefault(r["seed"], {})[r["arm"]] = r
    return R


def first_t(log, n):
    for row in log:
        if row[0] >= n:
            return row[5]
    return np.nan


def main(path, reg_path):
    R, G = load(path), load(reg_path)
    seeds = sorted(s for s in R if all(a in R[s] for a in ARMS))
    man = {json.loads(l)["sha"] for l in open("results/latent_corr/manifest.jsonl")}
    print(f"complete instances {len(seeds)} {seeds}; hash overlap with fit/val/dev: "
          f"{sum(R[s]['P0']['sha'] in man for s in seeds)}")
    print("load1 before runs: " + ", ".join(f"{R[s][a]['load1_before']:.2f}" for s in seeds for a in ARMS))
    print("arm order: " + "; ".join(f"{s}: " + " ".join(sorted(ARMS, key=lambda a: R[s][a]["order_pos"])) for s in seeds))
    bad = [(s, a) for s in seeds for a in ARMS
           if R[s][a]["obj"] is not None and R[s][a]["bound"] is not None and R[s][a]["bound"] > R[s][a]["obj"] + 1e-6]
    print(f"certification: LB > incumbent: {bad or 'none'}; statuses {sorted({R[s][a]['status'] for s in seeds for a in ARMS})}")
    # determinism: node-matched trajectories must equal the registered run
    mism = []
    for s in seeds:
        for a in ARMS:
            if s in G and a in G[s]:
                g = {row[0]: row[1] for row in G[s][a]["log"]}
                for row in R[s][a]["log"]:
                    if row[0] in g and row[0] <= 2000 and abs(g[row[0]] - row[1]) > 1e-6:
                        mism.append((s, a, row[0])); break
    print(f"determinism vs registered run (LB by node count ≤ 2000): mismatches {mism or 'none'}")

    L0 = {s: R[s]["P0"]["log"][0][1] for s in seeds}
    U0 = {s: [row[2] for row in R[s]["P0"]["log"] if row[2] is not None and np.isfinite(row[2])][0] for s in seeds}
    pp = lambda s, v: 100 * (v - L0[s]) / (U0[s] - L0[s])
    n = len(seeds)

    def table(name, f):
        vals = {a: np.array([f(s, a) for s in seeds]) for a in ARMS}
        print(f"\n== {name} (mean, Δ vs hybrid, wins/losses, Wilcoxon p) ==")
        for a in ARMS:
            d = vals[a] - vals["P0"]
            p = wilcoxon(d).pvalue if a != "P0" and np.any(d != 0) and n >= 2 else np.nan
            print(f"  {a} {LAB[a]:22s} {vals[a].mean():7.3f}  Δ {d.mean():+.3f}  ({int((d > 0).sum())}/{int((d < 0).sum())})  p {p:.3f}")
        return vals

    prim = table(f"PRIMARY: LB at {T:.0f} s wall (% of initial gap)", lambda s, a: pp(s, at(R[s][a]["log"], 5, T)))
    for t in (60, 180):
        table(f"LB at {t} s", lambda s, a, t=t: pp(s, at(R[s][a]["log"], 5, t)))
    table(f"LB-time AUC over [0, {T:.0f} s]", lambda s, a: auc(R[s][a]["log"], T, L0[s], U0[s] - L0[s]))
    for k in (500, 1000, 2000):
        table(f"LB at {k} nodes", lambda s, a, k=k: pp(s, at(R[s][a]["log"], 0, k)))
    table("nodes in 120 s", lambda s, a: at([[r[5], r[0]] + r[2:] for r in R[s][a]["log"]], 0, T))
    table("seconds to 2,000 nodes", lambda s, a: first_t(R[s][a]["log"], 2000))

    print("\n== Attribution at 120 s (P4 − other; wins/losses; rule needs mean > 0 and ≥ 8/10) ==")
    for b in ("P3", "P5", "P2"):
        d = prim["P4"] - prim[b]
        print(f"  P4 − {b}: {d.mean():+.3f} ({int((d > 0).sum())}/{int((d < 0).sum())})")
    d = prim["P2"] - prim["P0"]
    p = wilcoxon(d).pvalue if np.any(d != 0) and n >= 2 else 1.0
    print(f"\n== Practical rule: P2 − P0 at 120 s {d.mean():+.3f}, {int((d > 0).sum())}/{n}, p {p:.3f} "
          f"(rule: mean > 0, ≥ 7/10, p < 0.05)")

    print("\n== Profile over the whole run (mean seconds per run; ms per node / per deep node) ==")
    keys = ["enc_shallow", "obs_shallow", "obs_deep", "zeros_deep", "leafprob", "path", "tokens", "feat", "infer"]
    for a in ARMS:
        rs = [R[s][a] for s in seeds]
        N = np.mean([x["nodes"] for x in rs]); D = np.mean([max(x["prop_calls"], 1) for x in rs])
        lp = np.mean([x["lp_time"] for x in rs]); pc = np.mean([x["pc_time"] for x in rs])
        wall = np.mean([x["wall"] for x in rs]); cpu = np.mean([x["cpu"] for x in rs])
        comp = {k: np.mean([x["prof"].get(k, 0.0) for x in rs]) for k in keys}
        rest = wall - lp - pc - sum(comp.values())
        deep = sum(comp[k] for k in ("obs_deep", "zeros_deep", "path", "tokens", "feat", "infer"))
        print(f"  {a} {LAB[a]:22s} wall {wall:5.1f} s, CPU {cpu:5.1f} s, nodes {N:6.0f}, deep nodes {D:6.0f}, "
              f"encoder calls {np.mean([x['encoder_calls'] for x in rs]):4.0f}, peak RSS {np.mean([x['peak_rss_mb'] for x in rs]):5.0f} MB")
        print(f"      encoder {comp['enc_shallow']:5.1f} s ({1000*comp['enc_shallow']/np.mean([x['encoder_calls'] for x in rs]):4.0f} ms/call) | "
              f"LP {lp:5.1f} s ({1000*lp/N:4.1f} ms/node) | PC-0 {pc:4.2f} s | rest of solver {rest:5.1f} s ({1000*rest/N:4.1f} ms/node)")
        if a != "P0":
            print("      deep-node path per deep node (ms): " + ", ".join(
                f"{k} {1000*comp[k]/D:.2f}" for k in ("obs_deep", "zeros_deep", "path", "tokens", "feat", "infer"))
                  + f" | total {1000*deep/D:.2f} | leafprob {1000*comp['leafprob']/N:.2f} ms/node | shallow obs {comp['obs_shallow']:.2f} s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
