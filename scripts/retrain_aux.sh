#!/usr/bin/env bash
# retrain_aux.sh ARM — does the dynamics loss help the POLICY when it shapes
# the encoder from the start? Two arms trained FROM SCRATCH on the v3
# product-SB data, identical except for the dynamics loss:
#   dyn   : policy + value + size + ctg + integrality losses + 0.5 * L_dyn
#   nodyn : the same losses, no L_dyn (dynamics gets no gradient)
# Same data split, batch 16, lr 1e-3 (the Phase-1 rate), <= 15 epochs,
# patience 4 on validation policy accuracy.
#   eval  : fresh-node SB evaluation of both arms vs the v3 Phase-1 policy
# Writes checkpoints/v3aux/ARM/ and $JOB_OUT; best checkpoints are pushed.
set -u
ARM=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=data/sb_product
CK=checkpoints/v3aux
[ -d "$D/easy" ] || { echo "missing $D"; exit 1; }
case "$ARM" in
  dyn|nodyn)
    mkdir -p "$CK/$ARM"
    echo "$CK/$ARM/phase4_best.pt" >> "$JOB_OUT/push_paths.txt"
    if [ "$ARM" = dyn ]; then extra="--phase4_dyn --training.phase4_dyn_path_len 8"; else extra="--phase4_all"; fi
    echo "== plan: arm $ARM from scratch, <= 15 epochs, lr 1e-3, batch 16"
    python scripts/train_highs.py --data_dir "$D/easy" "$D/medium" --ckpt_dir "$CK/$ARM" \
        --phase 4 $extra --training.batch_size 16 --training.lr_phase4 1e-3 \
        --training.epochs_phase4 15 --training.patience 4 --training.num_workers 4 \
        > "$JOB_OUT/raw.log" 2>&1
    rc=$?
    tr '\r' '\n' < "$JOB_OUT/raw.log" | grep -E "\[Phase4\]|Saved best|Early stop|Found|Traceback|Error" \
        | grep -v "memory mapping" > "$JOB_OUT/summary.txt"
    tail -c 20000 "$JOB_OUT/raw.log" | tr '\r' '\n' | grep -v -E "it/s\]|s/it\]" | tail -30 > "$JOB_OUT/tail.txt"
    rm -f "$JOB_OUT/raw.log"
    cat "$JOB_OUT/summary.txt"
    exit $rc ;;
  eval)
    mkdir -p "$JOB_OUT/sb_eval"
    cp results/sb_eval/nodes_easy_*.npz results/sb_eval/nodes_medium_*.npz "$JOB_OUT/sb_eval/"
    cks="checkpoints/v3/phase1_best.pt"
    for a in dyn nodyn; do [ -f "$CK/$a/phase4_best.pt" ] && cks="$cks $CK/$a/phase4_best.pt"; done
    python tools/sb_imitation_eval.py --tiers easy medium --checkpoints $cks --workers 3 \
        --out "$JOB_OUT/sb_eval" 2>&1 | grep -v -E "Warning|warnings.warn|load_weights_only" | tail -60
    rm -f "$JOB_OUT"/sb_eval/nodes_*.npz ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
