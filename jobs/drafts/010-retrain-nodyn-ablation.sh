#!/usr/bin/env bash
# 010 — ablation: Phase-4 joint settings WITHOUT the dynamics loss (easy+medium,
# batch 16, <= 10 epochs), then the alignment check. Compare with job 007.
bash scripts/retrain_phase4_nodyn.sh 10 3
