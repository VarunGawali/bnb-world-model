#!/usr/bin/env bash
# 017c — restore job 017's results/v3_branching/medium.* from the runner's
# backup branch (the conflict recovery re-applied only results/jobs/017-*).
# Reads only the local backup branch; writes results/v3_branching/.
set -u
B=runner-backup/017-v3-branching-medium
git rev-parse --verify "$B" >/dev/null 2>&1 || { echo "no backup branch $B"; git branch --list 'runner-backup/*'; exit 1; }
git checkout "$B" -- results/v3_branching/ && ls -l results/v3_branching/
