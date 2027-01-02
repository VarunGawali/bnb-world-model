"""Summarise the incremental-propagation microbenchmark.

python tools/latent_prop_incremental_analyze.py results/latent_corr/incremental_bench.jsonl
"""
import json, sys
import numpy as np

R = [json.loads(l) for l in open(sys.argv[1])]
seeds = sorted({r["seed"] for r in R}); arms = ["P3", "P4", "P5"]
lab = {"P3": "copy+G", "P4": "pretrained dyn+G", "P5": "new transition+G"}
g = {(r["seed"], r["arm"], r["variant"]): r for r in R}
print(f"instances {seeds} (dev, not test), 1,500 nodes, one process, all libraries 1 thread; "
      f"thread violations other than none: {[k for k, r in g.items() if r['threads_violations']]}")
print("\n== deep-node propagation latency (ms per deep node; timing runs) and identical trees ==")
for a in arms:
    row = []
    for v in ("replay", "inc32", "inc16"):
        row.append(f"{v} {np.mean([g[(s, a, v)]['prop_ms'] for s in seeds]):5.2f}")
    same = all(abs(g[(s, a, 'inc32')]['lb_at_nodes'] - g[(s, a, 'replay')]['lb_at_nodes']) < 1e-9 for s in seeds)
    print(f"  {a} {lab[a]:18s} " + " | ".join(row) + f" | inc32 final LB identical to replay: {same}")
print("\n== same tree, both computed (verify runs): per deep node ms, agreement, max |logit diff| ==")
for a in arms:
    for v in ("verify32", "verify16"):
        rs = [g[(s, a, v)] for s in seeds]
        rep = np.mean([1000 * r["prof"]["t_replay"] / r["deep_nodes"] for r in rs])
        inc = np.mean([1000 * r["prof"]["t_inc"] / r["deep_nodes"] for r in rs])
        print(f"  {a} {v}: replay {rep:5.2f} ms, incremental {inc:5.2f} ms ({inc / rep:4.2f}x); "
              f"choice agreement {np.mean([r['agree'] for r in rs]):.4f} over {sum(r['n_verified'] for r in rs)} nodes; "
              f"max |logit diff| {max(r['max_logit_err'] for r in rs):.4f}")
print("\n== memory (cached corrected states; parents freed after both children) ==")
for v in ("inc32", "inc16"):
    rs = [g[(s, a, v)] for s in seeds for a in arms]
    print(f"  {v}: peak cached {np.mean([r['peak_state_mb'] for r in rs]):5.0f} MB ({np.mean([r['peak_states'] for r in rs]):.0f} states, "
          f"{np.mean([r['peak_state_mb'] / max(r['peak_states'], 1) for r in rs]) * 1024:.0f} KB each); "
          f"peak RSS {np.mean([r['peak_rss_mb'] for r in rs]):5.0f} MB vs replay "
          f"{np.mean([g[(s, a, 'replay')]['peak_rss_mb'] for s in seeds for a in arms]):5.0f} MB")
