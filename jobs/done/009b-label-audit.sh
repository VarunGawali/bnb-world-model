#!/usr/bin/env bash
# 009b — audit the stored strong-branching labels: do they prefer near-integral
# variables (as a sum/max-of-gains score would)? Compares the HiGHS data
# (used for all training) with the Ecole/SCIP data. CPU only, read-only.
set -u
V="$(cd .. && pwd)/bnb-world-model/bnb-world-model/data"
echo "== plan: label fractionality audit on highs_trajectories and Ecole trajectories (read-only)"
python tools/label_audit.py --data_dir "$V/highs_trajectories/easy" "$V/highs_trajectories/medium" \
   "$V/highs_trajectories/hard" "$V/trajectories/SC-easy" "$V/trajectories/SC-medium" \
   --max_files 150 --out "$JOB_OUT/label_audit.json"
echo "== done"
