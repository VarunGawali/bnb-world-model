#!/usr/bin/env bash
# 008 — split the held-out dynamics loss into its terms (latent transition,
# per-variable, bound, reward) with scale-free checks (error vs copy
# baseline, cosine, latent spread) for phase3 / old phase4 / new heads /
# new joint checkpoints. Easy+medium held-out paths, then hard (unseen by
# the joint run). Read-only on data; writes only $JOB_OUT.
set -u
DATA="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data/highs_trajectories"
CKS="checkpoints/highs_retrain/phase4_final.pt checkpoints/retrain_v2/heads/phase4_best.pt checkpoints/retrain_v2/joint/phase4_best.pt"
echo "== plan: alignment breakdown, 300 paths easy+medium, 150 paths hard"
echo "== easy+medium"
python tools/eval_dyn_alignment.py --data_dir "$DATA/easy" "$DATA/medium" \
  --ref checkpoints/highs_retrain/phase3_best.pt --ckpts $CKS --batches 300 \
  --out "$JOB_OUT/easy_medium.json" 2>&1 | grep -v -E "Warning|warnings.warn|load_weights_only"
echo "== hard"
python tools/eval_dyn_alignment.py --data_dir "$DATA/hard" \
  --ref checkpoints/highs_retrain/phase3_best.pt --ckpts $CKS --batches 150 \
  --out "$JOB_OUT/hard.json" 2>&1 | grep -v -E "Warning|warnings.warn|load_weights_only"
echo "== done"
