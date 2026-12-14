#!/usr/bin/env bash
# fix.sh — one-off recovery for the lab clone (2026-12-13): the runner's
# results commit for job 010 conflicted with queue edits on GitHub. Run as:
#   git rebase --abort ; git fetch ; git show @{u}:fix.sh | bash
# Keeps a backup branch, matches the clone to GitHub (tracked files only;
# data/, runner.log and other untracked files are untouched), re-applies the
# job-010 results and checkpoints, pushes them, and restarts the runner.
set -u
cd /media/capslab/25328c40-6967-4f83-80f4-e20c510e0a63/varun/cutworld || exit 1
B=claude/pensive-ramanujan-9z4hey
echo "== stopping any runner"; pkill -f lab_runner.sh; sleep 1
[ -d .git/rebase-merge ] || [ -d .git/rebase-apply ] && git rebase --abort
git checkout -q "$B" 2>/dev/null
SAVED=$(git rev-parse HEAD)
git branch -f runner-backup/010 "$SAVED"
echo "== backup branch runner-backup/010 -> $SAVED"
git fetch -q origin "$B" || { echo "fetch failed (network?) — rerun later"; exit 1; }
git reset -q --hard "origin/$B"
P="results/jobs/010-retrain-nodyn-ablation checkpoints/retrain_v2/joint_nodyn/phase4_best.pt checkpoints/retrain_v2/joint_nodyn/phase4_final.pt"
if git checkout "$SAVED" -- $P 2>/dev/null; then
  git add -f $P
  git commit -q -m "lab runner: results of 010-retrain-nodyn-ablation" && echo "== committed 010 results"
  for i in 1 2 3 4; do
    git push -q origin "$B" && { echo "== pushed"; break; }
    echo "push failed, retry $i"; sleep 20; git pull -q --rebase origin "$B" || git rebase --abort
  done
else
  echo "!! 010 results not found in $SAVED (nothing re-applied)"
fi
echo "== restarting runner"
setsid nohup bash scripts/lab_runner.sh >> runner.log 2>&1 < /dev/null &
sleep 5; tail -3 runner.log
git status -sb | head -2
