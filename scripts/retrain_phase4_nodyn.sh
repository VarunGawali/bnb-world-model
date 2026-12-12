#!/usr/bin/env bash
# retrain_phase4_nodyn.sh EPOCHS PATIENCE — ABLATION of the joint run: identical
# settings (easy+medium, batch 16) but WITHOUT the dynamics loss (encoder
# and heads train, dynamics gets no gradient). Original header of the joint
# script: Phase-4 joint retrain (encoder +
# dynamics + heads, 0.5 * L_dyn) on EASY + MEDIUM instances only, so the
# large hard graphs cannot run the GPU out of memory. Then checks that the
# encoder really trained and still agrees with the dynamics model
# (tools/eval_dyn_alignment.py on held-out paths).
# Reads the training data in the user's old folder (read-only); writes
# checkpoints/retrain_v2/joint/ and $JOB_OUT.
set -u
EPOCHS=$1; PATIENCE=$2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data/highs_trajectories"
CK="checkpoints/retrain_v2/joint_nodyn"
echo "== plan: ABLATION Phase 4 without dynamics loss on easy+medium, <= $EPOCHS epochs, patience $PATIENCE,"
echo "   batch 16, dynamics paths <= 8 -> $CK; then encoder/dynamics alignment check"
[ -f checkpoints/highs_retrain/phase3_best.pt ] || { echo "missing phase3_best.pt"; exit 1; }
mkdir -p "$CK"
cp -n checkpoints/highs_retrain/phase3_best.pt "$CK/phase3_best.pt"
for f in phase4_best.pt phase4_final.pt; do echo "$CK/$f" >> "$JOB_OUT/push_paths.txt"; done
t0=$(date +%s)
python scripts/train_highs.py --data_dir "$DATA/easy" "$DATA/medium" \
    --ckpt_dir "$CK" --phase 4 --phase4_all \
    --training.epochs_phase4 "$EPOCHS" --training.patience "$PATIENCE" \
    --training.batch_size 16 --training.num_workers 4 \
    > "$JOB_OUT/raw.log" 2>&1
rc=$?
tr '\r' '\n' < "$JOB_OUT/raw.log" | grep -E "\[Phase4\]|Saved best|Early stop|Found|Traceback|Error" \
    | grep -v "memory mapping" > "$JOB_OUT/summary.txt"
tail -c 20000 "$JOB_OUT/raw.log" | tr '\r' '\n' | grep -v "it/s\]\|s/it\]" | tail -40 > "$JOB_OUT/tail.txt"
rm -f "$JOB_OUT/raw.log"
echo "== training exit $rc after $(( ($(date +%s) - t0) / 60 )) min"
cat "$JOB_OUT/summary.txt"
if grep -q "skipped OOM" "$JOB_OUT/summary.txt"; then
  echo "!! some batches were skipped for memory (see summary)"; fi
ls -l "$CK"

echo "== alignment check on held-out easy+medium paths"
ck_list="$CK/phase4_best.pt checkpoints/retrain_v2/joint/phase4_best.pt"
[ -f checkpoints/retrain_v2/heads/phase4_best.pt ] && ck_list="$ck_list checkpoints/retrain_v2/heads/phase4_best.pt"
python tools/eval_dyn_alignment.py --data_dir "$DATA/easy" "$DATA/medium" \
    --ref checkpoints/highs_retrain/phase3_best.pt --ckpts $ck_list \
    --batches 300 --out "$JOB_OUT/alignment.json" 2>&1 | grep -v -E "Warning|warnings.warn|load_weights_only"
exit $rc
