#!/usr/bin/env bash
# 001 — environment check + publish the trained checkpoints for CPU analysis.
# Read-only except: results/jobs/001-env-check/ and push_paths.txt.
set -u
echo "== plan: report environment, run unit tests, load checkpoint, publish 4 checkpoints"
echo "== host $(hostname)  clone $(pwd)  commit $(git rev-parse --short HEAD)"
echo "== python"; which python; python --version
python - <<'PY'
import importlib
for m in ["torch", "torch_geometric", "highspy", "pyscipopt", "numpy", "scipy", "yaml", "pytest"]:
    try:
        mod = importlib.import_module(m); print(f"{m:16s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"{m:16s} MISSING ({e.__class__.__name__})")
import torch
print("cuda", torch.cuda.is_available(), torch.cuda.device_count(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
echo "== nvidia-smi"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo "== checkpoints"; ls -lh checkpoints/highs_retrain/ 2>&1
echo "== load phase4_final"
python - <<'PY'
from bnb_wm.model.world_model import BnBWorldModel
from bnb_wm.training.checkpoint import load_weights_only
m = BnBWorldModel()
load_weights_only(m, "checkpoints/highs_retrain/phase4_final.pt", device="cpu")
print("loaded; report:", getattr(m, "_load_report", None))
PY
echo "== unit tests"
python -m pytest -q tests 2>&1 | tail -5 || echo "pytest unavailable"
# publish checkpoints (each < 95 MB) so analysis can run in the cloud on CPU
for f in phase3_best phase3_final phase4_best phase4_final; do
  [ -f "checkpoints/highs_retrain/$f.pt" ] && echo "checkpoints/highs_retrain/$f.pt" >> "$JOB_OUT/push_paths.txt"
done
echo "== done"
