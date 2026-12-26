# Agent instructions

Read `CLAUDE.md` (architecture, code map, commands, rules) and
`docs/PROJECT_STATE.md` (current results, known issues, decisions, plan)
before doing anything. They are the single source of project context and
apply to every coding agent working in this repository. Update
`docs/PROJECT_STATE.md` at the end of each work session.

## Agent bridge (Codex ↔ Claude) — `agent-bridge/`

Full protocol in `agent-bridge/README.md`.

- Claude (cloud session) writes tasks to `agent-bridge/to-codex/task.md` when
  it gets stuck or needs papers/research.
- **When the user says** "Check `agent-bridge/to-codex/task.md`, complete the
  research/coding task, and push the results to `agent-bridge/from-codex/`":
  1. Pull the branch named in the task and read `task.md` plus the files it
     points to.
  2. Do the task within its constraints (primary sources, no invented
     citations or numbers; code changes only where the task allows, with
     tests run).
  3. Write `agent-bridge/from-codex/<task-id>-report.md` (summary, findings,
     sources with links, open questions) and any requested files.
  4. Set `Status: done` (or `blocked` with the reason) in `task.md`, commit
     and push to the same branch.
- The user then tells Claude: "Pull the latest changes and read
  `agent-bridge/from-codex/` to continue."
