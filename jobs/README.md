# Lab-PC job queue

`scripts/lab_runner.sh` (running in tmux on the lab PC) executes the first
`jobs/queue/*.sh` by name, then moves it to `jobs/done/` and pushes
`results/jobs/<job>/{log.txt,status.json}` plus `results/` back to this branch.

Writing a job (Claude):
- Self-contained bash, runs from the clone root with `PYTHONPATH=.`,
  `CUDA_VISIBLE_DEVICES` set by the runner and `$JOB_OUT` = its results folder.
- Write outputs only under `results/` (or list extra in-clone paths, each
  < 95 MB, in `$JOB_OUT/push_paths.txt`).
- No sudo, no installs, nothing outside the clone; print what it will do first.
- Long jobs: checkpoint progress so a rerun can resume.

Rules learned the hard way:
- Never move, rename or edit a job in `jobs/queue/` that may already be
  running (the runner takes the first one by name). Queue a new job instead.
- If a results push conflicts, the runner aborts the rebase, resets to GitHub
  and re-applies only `results/jobs/<job>/` and the files in `push_paths.txt`
  (a backup branch `runner-backup/<job>` keeps the original commit).
