#!/usr/bin/env bash
# 022 — GPU repeat of the primal study: hybrid d<=6 with no dive, root dives
# (4 LP / learned completion-cost head) and periodic dives (every 200 nodes,
# <=10% of elapsed time), against default SCIP, 300 s, all in one batch.
# Part A: standard medium instances (seeds 0 2 3 x 5), all 6 rows (~1.9 h).
# Part B: 15 fresh medium instances (seeds 740100-740114, disjoint from all
# training), periodic rows + SCIP only (~1 h), to firm up the SCIP comparison.
# Writes only results/v3_primal/ (pushed) and $JOB_OUT.
set -u
[ -f checkpoints/v3/joint/phase4_best.pt ] || { echo "missing v3 checkpoint"; exit 1; }
[ -f results/imagined_dive/head_cc.pt ] || { echo "missing head_cc.pt"; exit 1; }
mkdir -p results/v3_primal
echo "results/v3_primal/medium_gpu.jsonl" >  "$JOB_OUT/push_paths.txt"
echo "results/v3_primal/medium_gpu_fresh.jsonl" >> "$JOB_OUT/push_paths.txt"
echo "== plan: A) 15 inst x 6 rows; B) 15 fresh inst x 3 rows; 300 s each (~3 h)"
python tools/run_benchmark.py --tier medium --seeds 0 2 3 --n_instances 5 \
    --rows_include hybrid_d6 hybrid_d6_lp4 hybrid_d6_learn hybrid_d6_lp4_p hybrid_d6_learn_p scip_default \
    --time_limit 300 --workers 4 --device cuda --checkpoint checkpoints/v3/joint/phase4_best.pt \
    --out results/v3_primal/medium_gpu.jsonl 2>&1 | grep -E "^\[|Error|Traceback" | tail -120
python tools/run_benchmark.py --tier medium --seeds $(seq 740100 740114) --n_instances 1 \
    --rows_include hybrid_d6_lp4_p hybrid_d6_learn_p scip_default \
    --time_limit 300 --workers 4 --device cuda --checkpoint checkpoints/v3/joint/phase4_best.pt \
    --out results/v3_primal/medium_gpu_fresh.jsonl 2>&1 | grep -E "^\[|Error|Traceback" | tail -60
echo "== done"
