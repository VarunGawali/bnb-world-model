#!/usr/bin/env bash
# 004 — rerun of the 003 pilot for the joint mode only, after the memory fix
# (separate dynamics backward, path length <= 8, OOM batches skipped).
# Original 003 header: time one Phase-4 epoch in both fixed modes on a file
# subset, so the full retrain can be sized before it is queued.
#   heads : encoder + dynamics frozen, heads fine-tuned (fix for flaw 1)
#   joint : all parameters + 0.5 * L_dyn on raw path batches (--phase4_dyn)
# Both start from the existing phase3_best.pt (copied into a new folder).
# Reads the training data in the user's old folder (read-only).
# Writes only: checkpoints/retrain_v2_pilot/ (not pushed) and $JOB_OUT.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data/highs_trajectories"
FILES=${FILES:-300}
echo "== plan: Phase 4, 1 epoch, ${FILES} trajectory files, modes ${MODES:-joint}, GPU ${CUDA_VISIBLE_DEVICES:-?}"
echo "== data (read-only): $DATA"
for t in easy medium hard; do
  [ -d "$DATA/$t" ] || { echo "missing $DATA/$t"; exit 1; }
  echo "   $t: $(ls "$DATA/$t" | grep -c '^traj_[0-9]*\.npz$') files"
done
[ -f checkpoints/highs_retrain/phase3_best.pt ] || { echo "missing phase3_best.pt"; exit 1; }

# sample GPU memory every 15 s while the job runs
( while true; do
    nvidia-smi --id="${CUDA_VISIBLE_DEVICES:-1}" --query-gpu=memory.used,utilization.gpu \
      --format=csv,noheader,nounits >> "$JOB_OUT/gpu_mem.csv" 2>/dev/null
    sleep 15
  done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

for mode in ${MODES:-joint}; do
  CK="checkpoints/retrain_v2_pilot/$mode"
  mkdir -p "$CK"
  cp checkpoints/highs_retrain/phase3_best.pt "$CK/phase3_best.pt"
  extra=""; [ "$mode" = joint ] && extra="--phase4_dyn"
  echo "== $mode: start $(date '+%F %T')"
  t0=$(date +%s)
  python scripts/train_highs.py --data_dir "$DATA/easy" "$DATA/medium" "$DATA/hard" \
      --ckpt_dir "$CK" --phase 4 $extra \
      --training.epochs_phase4 1 --data.max_train_files "$FILES" --training.num_workers 4 \
      2>&1 | grep -v -E "Warning|warnings.warn|it/s\]|s/it\]" | tee "$JOB_OUT/$mode.log" | tail -20
  t1=$(date +%s)
  echo "$mode $((t1 - t0))" >> "$JOB_OUT/seconds.txt"
  echo "== $mode: $((t1 - t0)) s"
done
echo "== seconds per mode (1 epoch, $FILES files incl. val)"; cat "$JOB_OUT/seconds.txt"
echo "== peak GPU memory (MiB)"; sort -n "$JOB_OUT/gpu_mem.csv" | tail -1
echo "== done"
