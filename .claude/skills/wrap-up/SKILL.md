---
name: wrap-up
description: End-of-session handoff for CutWorld. Updates docs/PROJECT_STATE.md with new results, decisions, bugs and next steps from this session, then commits and pushes. Use when the user says wrap up, end session, save progress, or before switching to another workstream.
---

# Wrap up the session

## 1. Collect what changed

- `git log --oneline` since the last session-log date in
  `docs/PROJECT_STATE.md`, plus `git status` for uncommitted work.
- From this conversation: new results (exact numbers, tier, seeds, rows,
  checkpoint, commit), decisions the user made, bugs found or fixed,
  experiments started but not finished (where they run, where output goes),
  open questions for the user.

## 2. Update `docs/PROJECT_STATE.md`

- Set "Last updated" to today.
- §2 results: replace numbers only when a new run supersedes them; keep the
  run's provenance (files, commit, checkpoint). Never copy a number that
  wasn't measured.
- §4 known issues: remove fixed items (name the commit), add new ones.
- §5 decisions: add the user's decisions in their own terms, with the date.
- §6 plan: tick off finished steps; make the next step concrete enough that a
  fresh session can start it without asking.
- §7 session log: one or two lines — date, what was done, where artifacts are.

Keep the file tight: edit in place rather than appending duplicates, and
remove anything no longer true. If `CLAUDE.md` is now wrong (commands, paths,
rules), fix it too.

## 3. Commit

Commit uncommitted work that belongs to the project (not scratch files), then
the state doc, and push to the session branch. Finish with a three-line
summary for the user: what was done, what's running, what's next.
