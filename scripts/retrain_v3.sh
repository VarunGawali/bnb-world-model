#!/usr/bin/env bash
# retrain_v3.sh STAGE — retrain CutWorld on the product-SB data collected by
# tools/collect_sb_product.py (data/sb_product/{easy,medium}, lab job 009c).
#   p12   : Phase 1 (policy, product-SB imitation) + Phase 2 (value), from scratch
#   p3    : Phase 3 dynamics on raw paths, encoder frozen
#   joint : Phase 4 all parameters + 0.5 * L_dyn          -> checkpoints/v3/joint
#   nodyn : Phase 4 all parameters, NO dynamics loss       -> checkpoints/v3/nodyn
#           (ablation for the dynamics component; same settings as joint)
#   eval  : fresh product-SB evaluation of every v3 checkpoint
#           (tools/sb_imitation_eval.py on its cached fresh nodes)
# Writes only checkpoints/v3/ and $JOB_OUT; the best checkpoints are pushed.
set -u
STAGE=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=data/sb_product
CK=checkpoints/v3
mkdir -p "$CK"
[ -d "$D/easy" ] || { echo "missing $D/easy (run job 009c first)"; exit 1; }
echo "== plan: v3 stage $STAGE on $(ls $D/easy | wc -l) easy + $(ls $D/medium 2>/dev/null | wc -l) medium files"
run() {   # run train_highs.py, keep a filtered log
  python scripts/train_highs.py --data_dir "$D/easy" "$D/medium" --training.num_workers 4 "$@" \
      > "$JOB_OUT/raw.log" 2>&1
  local rc=$?
  tr '\r' '\n' < "$JOB_OUT/raw.log" | grep -E "PHASE|\[Phase|Epoch|Saved|Early stop|Found|Trainable|Traceback|Error" \
      | grep -v -E "memory mapping|it/s\]|s/it\]" >> "$JOB_OUT/summary.txt"
  tail -c 20000 "$JOB_OUT/raw.log" | tr '\r' '\n' | grep -v -E "it/s\]|s/it\]" | tail -30 > "$JOB_OUT/tail.txt"
  rm -f "$JOB_OUT/raw.log"
  return $rc
}
case "$STAGE" in
  p12)
    for f in phase1_best phase2_best; do echo "$CK/$f.pt" >> "$JOB_OUT/push_paths.txt"; done
    run --ckpt_dir "$CK" --phase 1 2 --training.batch_size 32 \
        --training.epochs_phase1 15 --training.epochs_phase2 10 ;;
  p3)
    echo "$CK/phase3_best.pt" >> "$JOB_OUT/push_paths.txt"
    run --ckpt_dir "$CK" --phase 3 --phase3_raw --training.phase3_path_len 16 \
        --training.phase3_seq_batch_size 4 --training.epochs_phase3 20 ;;
  joint|nodyn)
    mkdir -p "$CK/$STAGE"
    cp -n "$CK/phase3_best.pt" "$CK/$STAGE/phase3_best.pt"
    echo "$CK/$STAGE/phase4_best.pt" >> "$JOB_OUT/push_paths.txt"
    if [ "$STAGE" = joint ]; then extra="--phase4_dyn --training.phase4_dyn_path_len 8"; else extra="--phase4_all"; fi
    run --ckpt_dir "$CK/$STAGE" --phase 4 $extra --training.batch_size 16 \
        --training.epochs_phase4 10 --training.patience 3 ;;
  eval)
    cks=""
    for f in $CK/phase1_best.pt $CK/joint/phase4_best.pt $CK/nodyn/phase4_best.pt; do
      [ -f "$f" ] && cks="$cks $f"; done
    # reuse the cached fresh SB-labelled nodes (seeds 100-104 / 100-101)
    mkdir -p "$JOB_OUT/sb_eval"
    cp results/sb_eval/nodes_easy_*.npz results/sb_eval/nodes_medium_*.npz "$JOB_OUT/sb_eval/"
    python tools/sb_imitation_eval.py --tiers easy medium --checkpoints $cks \
        checkpoints/retrain_v2/joint/phase4_best.pt --workers 3 --out "$JOB_OUT/sb_eval" \
        2>&1 | grep -v -E "Warning|warnings.warn|load_weights_only" | tail -60
    rm -f "$JOB_OUT"/sb_eval/nodes_*.npz ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
cat "$JOB_OUT/summary.txt" 2>/dev/null
ls -l "$CK" "$CK"/*/ 2>/dev/null
