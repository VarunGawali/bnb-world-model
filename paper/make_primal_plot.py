"""Mean primal gap over time, hybrid (periodic dives) vs SCIP, from job 022.

python paper/make_primal_plot.py --out paper/
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0, "tools")
from analyze_benchmark import fix_scip_trace

ROWS = {"hybrid_d6_learn_p": ("Hybrid + periodic learned dives", "#1f5fa8", "-"),
        "hybrid_d6_lp4_p": ("Hybrid + periodic LP dives", "#4fa36b", "--"),
        "scip_default": ("SCIP default", "#c0392b", "-")}
FILES = ["results/v3_primal/medium_gpu.jsonl", "results/v3_primal/medium_gpu_fresh.jsonl"]


def step(trace, ts, best):
    pts = sorted((p[0], p[2]) for p in trace if p[2] is not None)
    out = np.ones_like(ts)
    for t, ub in pts:
        out[ts >= t] = min(1.0, (ub - best) / best)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper/"); a = ap.parse_args()
    by = defaultdict(dict)
    for f in FILES:
        for r in map(json.loads, open(f)):
            if r["row"] in ROWS:
                by[r["row"]][(r["seed"], r["idx"])] = r
    keys = sorted(by["scip_default"])
    best = {k: min(by[row][k]["obj"] for row in ROWS) for k in keys}
    ts = np.linspace(0, 300, 601)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for row, (lab, col, ls) in ROWS.items():
        g = np.mean([step(fix_scip_trace(by[row][k]), ts, best[k]) for k in keys], 0)
        ax.plot(ts, 100 * g, color=col, ls=ls, lw=1.8, label=lab)
    ax.set_yscale("log"); ax.set_xlim(0, 300); ax.set_ylim(0.5, 100)
    ax.set_xlabel("time (s)"); ax.set_ylabel("mean primal gap (%)")
    ax.set_title(f"Medium Set Cover, {len(keys)} instances, GPU", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(Path(a.out) / f"fig_primal_vs_scip.{ext}", dpi=200)
    print("saved", Path(a.out) / "fig_primal_vs_scip.pdf")


if __name__ == "__main__":
    main()
