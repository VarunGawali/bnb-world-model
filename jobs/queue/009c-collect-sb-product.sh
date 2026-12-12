#!/usr/bin/env bash
# 009c — collect product-SB training data (Codex collector, draft 011). CPU only,
# 4 workers, ~10-11 h; resumable (rerun skips finished instances). Data stays in
# data/sb_product/ (gitignored); only the label audit is pushed.
# CPU only. The lab runner starts in the clone root and exports JOB_OUT.
set -euo pipefail
echo "Collecting full product-SB trajectories with four CPU workers in data/sb_product/{easy,medium}"
echo "Up to 800 easy x 150 nodes and 120 medium x 100 nodes. Resume by rerunning this draft."
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
: "${JOB_OUT:?Run under scripts/lab_runner.sh or set JOB_OUT to an in-clone results folder}"
mkdir -p "$JOB_OUT"

# Shorter prefixes spread supervision across more independent graphs.
# Bound search time per file to leave headroom under the runner's 12 h limit.
python tools/collect_sb_product.py --tier easy --seeds {1200..1239} --instances 20 \
    --max_nodes 150 --time_limit 95 --workers 4 --check 3 --out data/sb_product
python tools/collect_sb_product.py --tier medium --seeds {1300..1311} --instances 10 \
    --max_nodes 100 --time_limit 720 --workers 4 --check 3 --out data/sb_product

# Keep the training files local. Only the runner log and audit go into results.
python tools/label_audit.py --data_dir data/sb_product/easy data/sb_product/medium \
    --max_files 20 --per_file 10 --out "$JOB_OUT/label_audit.json"
