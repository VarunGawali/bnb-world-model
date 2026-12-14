#!/usr/bin/env bash
# 002 — read-only inventory for the retrain: where is the training data, which
# layout is it in, and how much CPU / RAM / disk is free.
# Reads only inside the user's own folder (the parent of this clone).
# Writes only results/jobs/002-data-inventory/.
set -u
VARUN="$(cd .. && pwd)"
echo "== plan: list training-data files (traj_*.npz) under $VARUN (read-only),"
echo "   print one file's schema, report CPUs / RAM / disk / GPU. Nothing is modified."
echo "== machine"; nproc; free -g | head -2; df -h "$VARUN" | tail -1
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
echo "== ecole"; python -c "import ecole; print('ecole', ecole.__version__)" 2>&1 | tail -1
echo "== top-level of $VARUN"; ls -la "$VARUN"
echo "== directories holding traj_*.npz (count, size)"
find "$VARUN" -maxdepth 7 -name 'traj_*.npz' -printf '%h\n' 2>/dev/null | sort | uniq -c | sort -rn | head -30 \
  > "$JOB_OUT/traj_dirs.txt"
cat "$JOB_OUT/traj_dirs.txt"
while read -r n d; do echo "$(du -sh "$d" 2>/dev/null | cut -f1)  $d"; done < "$JOB_OUT/traj_dirs.txt"
echo "== other data-like dirs (*_cut.npz, latent caches, instances)"
find "$VARUN" -maxdepth 7 \( -name '*_cut.npz' -o -name '*.pkl' -o -name 'instances*' -o -name '*cache*' \) \
  -not -path '*/.git/*' -not -path '*/__pycache__*' 2>/dev/null | head -30
echo "== schema of one file per directory"
python - "$JOB_OUT/traj_dirs.txt" <<'PY'
import sys, glob, os, numpy as np
for line in open(sys.argv[1]):
    n, d = line.split(None, 1); d = d.strip()
    f = sorted(glob.glob(os.path.join(d, "traj_*.npz")))[0]
    z = np.load(f, allow_pickle=True)
    print(f"-- {d}  ({n} files)  sample {os.path.basename(f)}")
    for k in z.files:
        a = z[k]
        if a.dtype == object and a.ndim >= 1 and len(a):
            print(f"   {k:28s} object[{len(a)}] first {getattr(a[0], 'shape', type(a[0]).__name__)}")
        else:
            print(f"   {k:28s} {a.dtype} {a.shape}")
    vf = z["var_features"][0] if "var_features" in z.files else None
    if vf is not None:
        vf = np.asarray(vf, float)
        print("   var_features[0] col means:", np.round(vf.mean(0), 3).tolist())
PY
echo "== done"
