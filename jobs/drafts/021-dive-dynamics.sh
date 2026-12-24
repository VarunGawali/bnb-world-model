#!/usr/bin/env bash
# 021 (HELD in drafts until the horizon diagnostics are reviewed; collector
# shared-root bug fixed 2026-12-24, so data goes to a NEW folder) — fine-tune the v3 dynamics model on DIVE transitions (long chains of
# fixings to 1), so imagined diving sees in-distribution transitions.
#  1. collect dive paths (CPU, 4 workers, minutes): 300 easy + 100 medium
#     instances, 4 dives each (tools/collect_dive_paths.py), seeds disjoint
#     from evaluation (0-39, 100-104) and from the product-SB data
#  2. Phase 3 from the v3 joint checkpoint, encoder frozen, on dive paths +
#     the product-SB branching paths, paths <= 48, <= 10 epochs, lr 2e-4
# Writes data/dive_paths_v2/ (not pushed), checkpoints/v3dive2/ (best pushed), $JOB_OUT.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=checkpoints/v3dive2
[ -f checkpoints/v3/joint/phase4_best.pt ] || { echo "missing v3 checkpoint"; exit 1; }
echo "== 1. collect dive paths $(date '+%T')"
python tools/collect_dive_paths.py --tier easy --seeds $(seq 1400 1429) --instances 10 --workers 4 --out data/dive_paths_v2 2>&1 | tail -1
python tools/collect_dive_paths.py --tier medium --seeds $(seq 1500 1509) --instances 10 --workers 4 --out data/dive_paths_v2 2>&1 | tail -1
echo "== 2. fine-tune dynamics $(date '+%T')"
mkdir -p "$CK"
cp -n checkpoints/v3/joint/phase4_best.pt "$CK/phase2_best.pt"   # Phase 3 starts from this
echo "$CK/phase3_best.pt" >> "$JOB_OUT/push_paths.txt"
python scripts/train_highs.py --data_dir data/dive_paths_v2/easy data/dive_paths_v2/medium \
    data/sb_product/easy data/sb_product/medium --ckpt_dir "$CK" --phase 3 --phase3_raw \
    --training.phase3_path_len 48 --training.phase3_seq_batch_size 4 \
    --training.epochs_phase3 10 --training.lr_phase3 2e-4 --training.patience_phase3 4 \
    --training.num_workers 4 > "$JOB_OUT/raw.log" 2>&1
rc=$?
tr '\r' '\n' < "$JOB_OUT/raw.log" | grep -E "PHASE|\[Phase|Epoch|Saved|Early stop|Loaded|Found|Traceback|Error|depth|  [0-9] \|" \
    | grep -v -E "memory mapping|it/s\]|s/it\]" > "$JOB_OUT/summary.txt"
rm -f "$JOB_OUT/raw.log"
cat "$JOB_OUT/summary.txt"
echo "== done $(date '+%T') exit $rc"
exit $rc
