#!/usr/bin/env bash
# 009 — residual child-pair scorer at scale (Codex fix #1), frozen joint v2.
#  1. stats of the stored strong-branching scores (convention check)
#  2. extract shortlist features (top-5 by policy, imagined child pairs,
#     parent-only) from easy + medium trajectories, up to 16 nodes per file
#  3. train linear / MLP corrections (pair, parent-only, shuffled controls),
#     evaluate on the held-out test files (never seen by Phase 4)
# Reads the training data in the user's old folder (read-only). Writes the
# feature cache to checkpoints/retrain_v2/ (not pushed) and results to $JOB_OUT.
set -u
DATA="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data/highs_trajectories"
FEATS=checkpoints/retrain_v2/pair_feats.npz
echo "== plan: SB stats -> feature extraction (easy+medium) -> train/eval corrections"
[ -f checkpoints/retrain_v2/joint/phase4_best.pt ] || { echo "missing joint checkpoint"; exit 1; }
echo "== 1. SB score statistics"
python tools/pair_correction_train.py stats --data_dir "$DATA/easy" "$DATA/medium" "$DATA/hard" \
    --max_files 600 --out "$JOB_OUT/sb_stats.json" 2>&1 | grep -v -E "Warning|warnings.warn"
echo "== 2. extract features $(date '+%T')"
python tools/pair_correction_train.py extract --data_dir "$DATA/easy" "$DATA/medium" \
    --per_file 16 --out "$FEATS" 2>&1 | grep -v -E "Warning|warnings.warn|load_weights_only"
echo "== 3. train + evaluate $(date '+%T')"
python tools/pair_correction_train.py train --feats "$FEATS" --out_dir "$JOB_OUT" \
    2>&1 | grep -v -E "Warning|warnings.warn"
echo "== done $(date '+%T')"
