#!/usr/bin/env bash
# 007 — full Phase-4 retrain, joint with 0.5 * L_dyn, <= 8 epochs (~70 min each).
bash scripts/retrain_phase4.sh joint 8 3
