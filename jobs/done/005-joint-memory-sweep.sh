#!/usr/bin/env bash
# 005 — Phase-4 joint mode (--phase4_dyn): find a batch size / path length that
# fits in GPU memory without skipping batches. One epoch on 300 files each.
# Reads the training data in the user's old folder (read-only).
# Writes only: checkpoints/retrain_v2_pilot/ (not pushed) and $JOB_OUT.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data/highs_trajectories"
echo "== plan: joint Phase 4, 1 epoch x 300 files, configs (batch,path): 8,4  16,4  16,8"
[ -f checkpoints/highs_retrain/phase3_best.pt ] || { echo "missing phase3_best.pt"; exit 1; }
for cfg in "8 4" "16 4" "16 8"; do
  set -- $cfg; BS=$1; PL=$2; name="bs${BS}_pl${PL}"
  CK="checkpoints/retrain_v2_pilot/joint_$name"; mkdir -p "$CK"
  cp checkpoints/highs_retrain/phase3_best.pt "$CK/phase3_best.pt"
  t0=$(date +%s)
  python scripts/train_highs.py --data_dir "$DATA/easy" "$DATA/medium" "$DATA/hard" \
      --ckpt_dir "$CK" --phase 4 --phase4_dyn \
      --training.epochs_phase4 1 --data.max_train_files 300 --training.num_workers 4 \
      --training.batch_size "$BS" --training.phase4_dyn_path_len "$PL" \
      > "$JOB_OUT/raw_$name.log" 2>&1
  t1=$(date +%s)
  # tqdm writes \r-separated progress; split it so the epoch summary survives
  tr '\r' '\n' < "$JOB_OUT/raw_$name.log" | grep -E "\[Phase4\]|Traceback|Error" | grep -v "memory mapping" \
      > "$JOB_OUT/$name.txt"
  warn=$(grep -c "memory mapping failed" "$JOB_OUT/raw_$name.log")
  echo "== $name: $((t1 - t0)) s, allocator OOM warnings $warn"; cat "$JOB_OUT/$name.txt"
  rm -f "$JOB_OUT/raw_$name.log"
done
echo "== done"
