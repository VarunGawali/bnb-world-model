#!/usr/bin/env bash
# 020b — equal-time test of the learned dive on GPU (completion-cost head,
# head_cc.pt; real encodings refreshed every 2 / 4 steps, copy in between)
# against LP dives given the same wall-clock budget (deterministic first,
# then randomised top-3 restarts; best cover kept). Instances disjoint from
# all training seeds: medium 740100-740129 + 0/2/3 x 5, easy 740000-740029.
# Writes only results/imagined_dive/equal_time_* (pushed) and $JOB_OUT.
set -u
H=results/imagined_dive/head_cc.pt
[ -f "$H" ] || { echo "missing $H"; exit 1; }
[ -f checkpoints/v3/joint/phase4_best.pt ] || { echo "missing v3 checkpoint"; exit 1; }
echo "== plan: equal-time dives on GPU — medium fresh (30), medium standard (15), easy fresh (30)"
python tools/imagined_dive.py equal_time --tier medium --seeds $(seq 740100 740129) --n 1 \
    --head "$H" --device cuda --workers 4 --out results/imagined_dive/equal_time_medium_fresh.json 2>&1 | grep -v -i warn | tail -6
python tools/imagined_dive.py equal_time --tier medium --seeds 0 2 3 --n 5 \
    --head "$H" --device cuda --workers 4 --out results/imagined_dive/equal_time_medium_std.json 2>&1 | grep -v -i warn | tail -6
python tools/imagined_dive.py equal_time --tier easy --seeds $(seq 740000 740029) --n 1 \
    --head "$H" --device cuda --workers 4 --out results/imagined_dive/equal_time_easy_fresh.json 2>&1 | grep -v -i warn | tail -6
echo "== done"
