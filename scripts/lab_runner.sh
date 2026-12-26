#!/usr/bin/env bash
# lab_runner.sh — runs queued CutWorld jobs on the lab PC and pushes results back.
#
# Start once, inside the clone, in tmux:
#     tmux new -s cutworld
#     conda activate varun
#     bash scripts/lab_runner.sh            # GPU=1 POLL=300 MAX_HOURS=12 by default
# Detach with Ctrl-b d. Stop: `touch STOP` in the clone (finishes the current
# job first) or `tmux kill-session -t cutworld` (stops immediately).
#
# What it does, in a loop:
#   1. git pull (fast-forward only) on the current branch
#   2. picks the first jobs/queue/*.sh (sorted by name)
#   3. waits until the chosen GPU has enough free memory
#   4. runs it with bash, inside the clone, at low priority, with a timeout,
#      CUDA_VISIBLE_DEVICES=$GPU and PYTHONPATH=.
#   5. moves the job to jobs/done/, force-adds results/jobs/<job>/ (log,
#      status) plus results/ and any paths the job lists in
#      results/jobs/<job>/push_paths.txt (only inside the clone, each < 95 MB),
#      commits and pushes
#
# Safety: it never uses sudo, never installs anything, never writes outside
# this clone, and only executes scripts committed under jobs/queue/.

set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd -P)

GPU=${GPU:-1}
POLL=${POLL:-300}
MAX_HOURS=${MAX_HOURS:-12}
MIN_FREE_MB=${MIN_FREE_MB:-6000}
BRANCH=$(git rev-parse --abbrev-ref HEAD)

log() { echo "[$(date '+%F %T')] $*"; }

# one runner per clone
exec 9>"$ROOT/.runner.lock"
if ! flock -n 9; then log "another runner is active in this clone; exiting"; exit 1; fi

gpu_free_mb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1
}

abort_rebase() {   # never leave a half-finished rebase/merge behind
  [ -d .git/rebase-merge ] || [ -d .git/rebase-apply ] && git rebase --abort >/dev/null 2>&1
  [ -f .git/MERGE_HEAD ] && git merge --abort >/dev/null 2>&1
  return 0
}

reapply_results() {   # $1 = job; HEAD holds its local results commit
  local job=$1 saved
  saved=$(git rev-parse HEAD) || return 1
  git branch -f "runner-backup/$job" "$saved" >/dev/null 2>&1
  git reset -q --hard "origin/$BRANCH" || return 1
  local paths="results/jobs/$job"
  local pp="results/jobs/$job/push_paths.txt"
  git checkout "$saved" -- "results/jobs/$job" 2>/dev/null || return 1
  # every other results file the job's commit added or changed
  local f
  for f in $(git diff --name-only "origin/$BRANCH" "$saved" -- results/ 2>/dev/null); do
    git checkout "$saved" -- "$f" 2>/dev/null && paths="$paths $f"
  done
  if [ -f "$pp" ]; then
    while IFS= read -r p; do
      [ -n "$p" ] && git checkout "$saved" -- "$p" 2>/dev/null && paths="$paths $p"
    done < "$pp"
  fi
  # record the job as done if GitHub still has it queued
  [ -f "jobs/queue/$job.sh" ] && mkdir -p jobs/done && git mv -f "jobs/queue/$job.sh" "jobs/done/$job.sh"
  git add -f $paths >/dev/null 2>&1
  git commit -q -m "lab runner: results of $job"
}

push_results() {   # $1 = job name
  local job=$1 tries=0
  git add -A jobs/ >/dev/null 2>&1
  git add -f "results/" >/dev/null 2>&1
  local pp="results/jobs/$job/push_paths.txt"
  if [ -f "$pp" ]; then
    while IFS= read -r p; do
      [ -z "$p" ] && continue
      local abs; abs=$(realpath -m "$p")
      case "$abs" in "$ROOT"/*) ;; *) log "skip $p (outside clone)"; continue;; esac
      [ -e "$abs" ] || { log "skip $p (missing)"; continue; }
      local sz; sz=$(du -sm "$abs" | cut -f1)
      if [ "$sz" -ge 95 ]; then log "skip $p (${sz} MB >= 95 MB)"; continue; fi
      git add -f "$p"
    done < "$pp"
  fi
  git commit -q -m "lab runner: results of $job" || { log "nothing to commit"; return 0; }
  while [ $tries -lt 4 ]; do
    if git pull -q --rebase origin "$BRANCH" && git push -q origin "$BRANCH"; then
      log "pushed results of $job"; return 0
    fi
    abort_rebase
    # A conflict means the queue changed on GitHub while the job ran. GitHub's
    # jobs/ wins: re-apply only this job's results (+ listed files) on top.
    if git fetch -q origin "$BRANCH"; then
      reapply_results "$job" && git push -q origin "$BRANCH" && {
        log "pushed results of $job (re-applied on top of origin)"; return 0; }
    fi
    tries=$((tries + 1)); sleep $((tries * 30))
  done
  log "PUSH FAILED for $job — results are committed locally; will retry next cycle"
  return 1
}

log "runner started in $ROOT on branch $BRANCH (GPU $GPU, poll ${POLL}s, max ${MAX_HOURS}h/job)"
while true; do
  [ -f "$ROOT/STOP" ] && { log "STOP file found; exiting"; exit 0; }
  abort_rebase

  if ! git pull -q --ff-only origin "$BRANCH"; then
    log "git pull failed (local changes or network); retrying later"
    git push -q origin "$BRANCH" 2>/dev/null   # flush any unpushed results
    sleep "$POLL"; continue
  fi

  job_file=$(ls jobs/queue/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$job_file" ]; then sleep "$POLL"; continue; fi
  job=$(basename "$job_file" .sh)

  free=$(gpu_free_mb)
  if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_MB" ]; then
    log "GPU $GPU has ${free} MB free (< ${MIN_FREE_MB}); waiting"
    sleep "$POLL"; continue
  fi

  out="results/jobs/$job"; mkdir -p "$out"
  log "running $job (log: $out/log.txt)"
  start=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. JOB_OUT="$out" \
    timeout "$((MAX_HOURS * 3600))" nice -n 10 bash "$job_file" > "$out/log.txt" 2>&1
  rc=$?
  end=$(date +%s)
  printf '{"job": "%s", "exit_code": %d, "seconds": %d, "commit": "%s", "host": "%s", "gpu": "%s"}\n' \
    "$job" "$rc" "$((end - start))" "$(git rev-parse --short HEAD)" "$(hostname)" "$GPU" > "$out/status.json"
  log "$job finished with exit code $rc after $((end - start))s"

  mkdir -p jobs/done
  git mv -f "$job_file" "jobs/done/$job.sh" 2>/dev/null || mv -f "$job_file" "jobs/done/$job.sh"
  push_results "$job"
done
