#!/bin/sh
# Run only on the CPU machine holding the original training artifacts.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=.:${PYTHONPATH:-} BNB_THREADS=1 BNB_BASIS_MODE=parent
out=${1:-results/interventions/dp_fast_replay}
python - <<'PY'
from pathlib import Path
import json
policy=json.loads(Path("results/stage5/dp_frozen_policy.json").read_text())
heads=Path("checkpoints/latent_corr/stageB_heads")
chosen=json.loads((heads/"chosen.json").read_text())
required=[Path(policy["ckpt"]),Path(policy["norm"]),heads/"stats.pkl",
          heads/f"A_0_{chosen['A']}.pt", Path("checkpoints/v3/joint/phase4_best.pt")]
missing=[str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit("Frozen artifacts missing\n"+"\n".join(missing))
PY
sh tools/build_dp.sh
python -m pytest -q tests/test_dp_kernel.py
# Verify every eligible choice on a previously seen seed before timing.
python tools/revalidate_controlled.py --arms DPcheck --seeds 1600 --node_limit 500 \
    --time_limit 300 --out "$out.check.jsonl"
python - "$out.check.jsonl" <<'PY'
import sys,json
r,=map(json.loads,open(sys.argv[1]))
d=r["rerank"]
if r["nodes"]!=500 or r["thread_violations"] or d["rerank_nodes"]<1 or "rerank_max_error" not in d:
    raise SystemExit("Incomplete verification")
print("Verified",d["rerank_nodes"],"nodes, max gain error",d["rerank_max_error"],
      "directional contrast decision flips",d["rerank_asym_flips"])
PY
python tools/revalidate_controlled.py --arms A3 DP DPfast --node_limit 2000 \
    --seeds 750500 750501 750502 750503 750504 750505 750506 750507 \
    --time_limit 300 --out "$out.jsonl"
python tools/dp_replay.py --paired "$out.jsonl"
