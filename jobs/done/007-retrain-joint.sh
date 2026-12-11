#!/usr/bin/env bash
# 007 — full Phase-4 joint retrain (encoder + dynamics + heads, 0.5 * L_dyn) on
# easy + medium only (no OOM from hard graphs), <= 10 epochs (~55 min each),
# then the encoder/dynamics alignment check.
bash scripts/retrain_phase4_joint.sh 10 3
