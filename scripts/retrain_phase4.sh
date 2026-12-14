#!/usr/bin/env bash
# retrain_phase4.sh MODE EPOCHS PATIENCE — full Phase-4 retrain with the fixed
# trainer, starting from the existing phase3_best.pt. Used by lab jobs.
#   MODE heads : encoder + dynamics frozen, heads fine-tuned
#   MODE joint : all parameters + 0.5 * L_dyn (batch 16, dynamics paths <= 8)
# Reads the training data in the user's old folder (read-only); writes
# checkpoints/retrain_v2/MODE/ and $JOB_OUT (log summary + push list).
set -u
MODE=$1; EPOCHS=$2; PATIENCE=$3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data/highs_trajectories"
CK="checkpoints/retrain_v2/$MODE"
echo "== plan: Phase 4 ($MODE), all files, <= $EPOCHS epochs, patience $PATIENCE -> $CK"
[ -f checkpoints/highs_retrain/phase3_best.pt ] || { echo "missing phase3_best.pt"; exit 1; }
mkdir -p "$CK"
cp -n checkpoints/highs_retrain/phase3_best.pt "$CK/phase3_best.pt"
for f in phase4_best.pt phase4_final.pt; do echo "$CK/$f" >> "$JOB_OUT/push_paths.txt"; done
extra=""; bs=32
if [ "$MODE" = joint ]; then extra="--phase4_dyn --training.phase4_dyn_path_len 8"; bs=16; fi
t0=$(date +%s)
python scripts/train_highs.py --data_dir "$DATA/easy" "$DATA/medium" "$DATA/hard" \
    --ckpt_dir "$CK" --phase 4 $extra \
    --training.epochs_phase4 "$EPOCHS" --training.patience "$PATIENCE" \
    --training.batch_size "$bs" --training.num_workers 4 \
    > "$JOB_OUT/raw.log" 2>&1
rc=$?
tr '\r' '\n' < "$JOB_OUT/raw.log" | grep -E "\[Phase4\]|Saved best|Early stop|Found|Traceback|Error" \
    | grep -v "memory mapping" > "$JOB_OUT/summary.txt"
tail -c 20000 "$JOB_OUT/raw.log" | tr '\r' '\n' | grep -v "it/s\]\|s/it\]" | tail -40 > "$JOB_OUT/tail.txt"
rm -f "$JOB_OUT/raw.log"
echo "== exit $rc after $(( ($(date +%s) - t0) / 60 )) min"
cat "$JOB_OUT/summary.txt"
ls -l "$CK"
exit $rc
