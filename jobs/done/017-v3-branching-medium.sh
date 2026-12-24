#!/usr/bin/env bash
# 017 — solver-level branching study on MEDIUM (500x1000, 300 s) with the v3
# policy: genuine MF, PC-0, SB-4, policy at every node, hybrid d<=0/3/6.
# 15 instances (seeds 0 2 3 x 5), 4 workers, GPU for the neural rows.
# Writes only results/v3_branching/ (pushed) and $JOB_OUT.
set -u
echo "== plan: branching group, medium, 15 instances x 7 rows, 300 s each (~2.5 h)"
[ -f checkpoints/v3/joint/phase4_best.pt ] || { echo "missing v3 checkpoint"; exit 1; }
mkdir -p results/v3_branching
python tools/run_benchmark.py --tier medium --seeds 0 2 3 --n_instances 5 --group branching \
    --time_limit 300 --workers 4 --device cuda --checkpoint checkpoints/v3/joint/phase4_best.pt \
    --out results/v3_branching/medium.jsonl 2>&1 | grep -E "^\[|Error|Traceback" | tail -120
echo "== done"
