"""
Report for docs/research/cg-headroom.md.

    PYTHONPATH=. python tools/cg_headroom_report.py
"""
import json
from pathlib import Path

import numpy as np

TRACKS = ("r1_2", "r1_3", "r1_4", "r1_5", "r1_cont", "hr_cont", "zerohalf")


def main():
    R = [json.loads(l) for l in open("results/interventions/cg_headroom.jsonl")]
    F = {(r["tier"], r["seed"]): r for r in map(json.loads, open("results/interventions/frontier.jsonl"))}
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("Path E — CG separation headroom (pre-registered; amendment 1). Gap closed = 100 (LB − L0)/(U − L0), U = SCIP incumbent.\n")
    summ = {}
    for tier in ("medium", "hard"):
        X = sorted([r for r in R if r["tier"] == tier], key=lambda r: r["seed"])
        if not X:
            continue
        P(f"== {tier} ({len(X)} instances; U proven optimal on {sum(r['U_optimal'] for r in X)}) ==")
        P(f"  {'track':9s} {'gap closed % (mean)':>20s}  per instance (final round)   cuts  nnz  lp_ms  seed→mip best viol")
        for t in TRACKS:
            g = [r["tracks"][t][-1]["gap"] if r["tracks"][t] else 0.0 for r in X]
            cuts = [sum(x["cuts"] for x in r["tracks"][t]) for r in X]
            nnz = [np.mean([x["nnz_mean"] for x in r["tracks"][t] if x.get("nnz_mean")]) for r in X if any(x.get("nnz_mean") for x in r["tracks"][t])]
            lpm = [np.mean([x["lp_ms"] for x in r["tracks"][t] if x.get("lp_ms")]) for r in X if any(x.get("lp_ms") for x in r["tracks"][t])]
            sm = [(np.max([x.get("best_seed", 0) for x in r["tracks"][t]]), np.max([x.get("best_mip", 0) for x in r["tracks"][t]])) for r in X] if t != "zerohalf" else []
            P(f"  {t:9s} {np.mean(g):20.3f}  " + " ".join(f"{v:6.3f}" for v in g) +
              f"  {np.mean(cuts):5.1f} {np.mean(nnz) if nnz else 0:5.0f} {np.mean(lpm) if lpm else 0:6.1f}" +
              (f"   {np.mean([a for a, _ in sm]):.3f}→{np.mean([b for _, b in sm]):.3f}" if sm else ""))
            summ[(tier, t)] = float(np.mean(g))
        # separation certificates (rank-1, final round): dual bound and whether a certificate < VIOL
        P("  separation certificates (rank-1, per formulation): final-round dual bound mean / share < 0.01 / status")
        for t in TRACKS[:5]:
            d = [r["tracks"][t][-1].get("dual", np.nan) for r in X]
            P(f"    {t:8s} dual {np.nanmean(d):.3f}  certified(<0.01) {np.mean([x < 0.01 for x in d]):.2f}  "
              + ",".join(sorted(set(r["tracks"][t][-1].get("status", "?") for r in X))))
        # branching control
        br = []
        for r in X:
            f = F.get((tier, r["seed"]))
            if f:
                br.append(100 * (f["search"][-1]["bound"] - f["root"]) / (r["U"] - r["L0"]))
        if br:
            P(f"  control: 4 best-first branching expansions (frontier.jsonl): {np.mean(br):.3f}%  " + " ".join(f"{v:6.3f}" for v in br))
        P("")
    best_r1 = max((summ[(t_, k)] for t_ in ("medium", "hard") for k in TRACKS[:5] if (t_, k) in summ), default=0)
    allmean = {k: np.mean([summ[(t_, k)] for t_ in ("medium", "hard") if (t_, k) in summ]) for k in TRACKS[:5]}
    best_k = max(allmean, key=allmean.get)
    P(f"Best rank-1 formulation over all 10 instances: {best_k} at {allmean[best_k]:.3f}% mean gap closed "
      f"(medium {summ.get(('medium', best_k), 0):.3f}%, hard {summ.get(('hard', best_k), 0):.3f}%); higher-rank continuous "
      f"{np.mean([summ[(t_, 'hr_cont')] for t_ in ('medium', 'hard') if (t_, 'hr_cont') in summ]):.3f}%")
    Path("results/interventions/cg_headroom_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
