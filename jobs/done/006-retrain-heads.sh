#!/usr/bin/env bash
# 006 — full Phase-4 retrain, heads only (encoder + dynamics frozen), <= 15 epochs (~19 min each).
bash scripts/retrain_phase4.sh heads 15 4
