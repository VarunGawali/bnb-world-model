# Agent bridge (Claude ↔ Codex)

A file-based channel between the Claude cloud session and Codex. Both agents
work on the same GitHub branch; the user relays a one-line message between them.

```
agent-bridge/
  to-codex/task.md        the current task for Codex (written by Claude)
  from-codex/             Codex's results (report + any code/notes)
  archive/                finished tasks and results, moved here by Claude
```

## Flow

1. **Claude gets stuck or needs papers/research** → writes
   `agent-bridge/to-codex/task.md` from `task_template.md`, commits and pushes.
   Tells the user: *"Task for Codex is pushed."*
2. **User → Codex** (ChatGPT with Codex connected to this repo and branch):
   > Check `agent-bridge/to-codex/task.md`, complete the research/coding task,
   > and push the results to `agent-bridge/from-codex/`.
3. **Codex** does the task, writes `agent-bridge/from-codex/<task-id>-report.md`
   (plus any files it lists there), sets `Status: done` in `task.md`, pushes.
4. **User → Claude:**
   > Pull the latest changes and read `agent-bridge/from-codex/` to continue.
5. **Claude** pulls, reads the report, verifies key claims (runs code, checks
   numbers, checks citations against sources), records outcomes in
   `docs/PROJECT_STATE.md`, and moves the task and report to
   `agent-bridge/archive/<task-id>/`.

## Rules

- One open task at a time; `task.md` always holds the current one.
- Tasks are self-contained: the other agent has no chat history.
- Results are claims until verified by the receiving agent.
- Never invent citations or numbers; mark anything unverified.
- Code changes outside `agent-bridge/` only when the task asks for them, on
  the same branch, with tests run and listed in the report.
