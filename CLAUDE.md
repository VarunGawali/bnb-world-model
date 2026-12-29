# CutWorld (bnb-world-model)

Learned latent world model for Branch-and-Cut on MILPs. Owner: Varun Gawali
(MTech project, IIT Delhi, supervisor Prof. Hariprasad Kodamana).

**Read `docs/PROJECT_STATE.md` first.** It holds the current results, known
bugs, decisions and plan. Update it at the end of every work session (results,
decisions, what changed) — that file is how context carries between sessions.

## What the system is

- **Problem:** Set Cover MILPs, `min cᵀx s.t. Ax ≥ 1, x ∈ {0,1}`. Tiers:
  easy 200×400, medium 500×1000 (300 s), hard 1000×2000 (600 s).
  Generator: `gen_instance(n_rows, n_cols, rng, density=0.05)` in
  `tools/benchmark_solvers.py`.
- **Encoder:** bipartite variable/constraint graph (19-dim var, 5-dim con
  features padded to 19, 3-dim edge features) → 3-layer GATv2 → per-variable
  embeddings `h_vars` + cross-attention-pooled global latent `z`.
- **Dynamics:** 4-layer causal Transformer over direction-conditioned tokens,
  predicts a residual: `z' = LayerNorm(z + Δ)`; `_VarDynamics` updates every
  `h_vars` row so the policy can be re-applied to imagined states.
- **Heads:** policy, value, subtree size, cost-to-go, integrality (leaf),
  cut scorer, `dyn_bound` / `dyn_reward`.
- **Training curriculum:** Phase 1 policy imitation of strong branching (CE + KL)
  → 2 value → 3 dynamics (encoder frozen, overshooting 1→3) → 4 joint fine-tune
  → 5 cuts (optional).
- **Solver:** exact Python B&C over HiGHS LPs. The model only chooses among
  always-valid options (branch variable, valid Gomory cuts, node order), so
  pruning stays certified.

## Code map

| Path | What |
|---|---|
| `bnb_wm/model/` | `encoder.py`, `dynamics.py`, `heads.py`, `world_model.py` (`BnBWorldModel`) |
| `bnb_wm/solver/neural_bnb.py` | `NeuralBnBSolver` — the solver used for all reported results |
| `bnb_wm/solver/classical_bnb.py` | `pc0` (legacy `mf`), genuine most-fractional (`mf_true`, `branch_rule="mf"`), reliability branching |
| `bnb_wm/solver/lp_backend.py` | HiGHS wrapper, `LPResult.status`, shared search helpers |
| `bnb_wm/solver/config.py` | `SolverConfig` (one flag per component) |
| `bnb_wm/solver/gomory.py` | valid root Gomory cut generation |
| `bnb_wm/solver/bnb_solver.py` | **old** duplicate solver — do not use for results (see state doc) |
| `bnb_wm/features.py` | feature layout (single source of truth) |
| `bnb_wm/data/` | `datasets.py` (Transition/Sequence/RawSequence datasets), `labels.py` |
| `bnb_wm/training/` | `trainer.py` (all phases), `losses.py`, `checkpoint.py` (loader + layout converters) |
| `train.py`, `scripts/train_highs.py` | training entry points (see bugs: `train_highs.py` is broken) |
| `scripts/collect_with_cuts_v2.py` | Ecole/SCIP trajectory collector |
| `tools/run_benchmark.py` | parallel, resumable benchmark → JSONL; rows in `configs/benchmark_rows.yaml` |
| `tools/dive_baselines.py` | CPU diving controls with optional saved optima and directed fixings |
| `tools/analyze_benchmark.py` | tables, Wilcoxon, bootstrap CIs from the JSONL |
| `tools/dynamics_check.py` | offline dynamics accuracy check |
| `scripts/rebuttal_runs.sh` | the full corrected benchmark (resumable) |
| `paper/` | `anonymous-submission.tex` (ICLR 2027, rejected), `mtech_report.tex` (current report), `MTP_Presentation_updated.pptx`, plot scripts |
| `original_code/` | reference copies of pre-fix `dynamics.py` / `world_model.py` |

## Commands

```bash
export PYTHONPATH=.
python -m pytest -q tests            # 476 pass; 2 known failures in tests/test_dataset.py
# (plain `pytest` from the root also collects gnn_smoke_test.py, which fails)

# benchmark (needs a checkpoint; checkpoints/ is not in git)
python tools/run_benchmark.py --tier medium --seeds 0 2 3 --n_instances 10 \
    --group tables --workers 4 --checkpoint checkpoints/highs_retrain/phase4_final.pt \
    --reference results/v2/medium_ref.jsonl --out results/v2/medium.jsonl
python tools/analyze_benchmark.py results/v2/medium.jsonl ...

python paper/make_summary_plots.py --out paper/        # figures from table means
python paper/make_report_plots.py <jsonl...> --out paper/   # per-run figures (needs raw results)
```

- Checkpoint used for all results: `checkpoints/highs_retrain/phase4_final.pt`
  (lives on the user's server only). `phase4_best.pt` is the val-best one.
- `results/`, `checkpoints/`, `*.npz`, `*.pt` are gitignored. Commit result
  JSONL with `git add -f` so analysis can be done here without the server.
- No LaTeX in the cloud environment; the user compiles the `.tex` files locally.
- GPU experiments run on a lab PC **shared with the supervisor** (AnyDesk, 4
  parallel workers max). Never suggest installing tools there or touching
  anything outside the user's own clone; hand over one self-contained script
  per experiment and receive results through git (see state doc §5).
- Cloud sessions have 4 CPUs, 15 GB RAM, no GPU. Use the **bnb-world-model**
  environment (its setup script installs all dependencies).

## Rules for working on this project

- **Honest results.** Never claim a neural method completes, solves or beats a
  baseline unless the corrected harness shows it. Frame results constructively
  (lead with what works) but never overstate. Old "100% solved" numbers are invalid.
- **No retraining unless the user asks** — training needs their server.
- **Thread limits for any timing result:** call `bnb_wm.threads.limit()` before
  `numpy`/`torch` are imported (BLAS pools size at load), run one timed process
  per core budget, and record `bnb_wm.threads.runtime_info()` with the results.
  Before 2026-12-29 this was not done (see `results/latent_corr/thread_audit.md`).
- **HiGHS time limits are cumulative across `run()` calls** on one `Highs`
  object; always offset by `getRunTime()` (see `lp_backend._run`). An LP that
  stops on time limit must never be treated as infeasible.
- Prune only on certified infeasibility, integrality or a bound comparison;
  report "optimal" only when no open or unresolved node remains.
- Keep answers short and in crisp points; the user dislikes long plans.
- Do not put model names/identifiers in commits, code or documents.
- Develop on the session branch given in the system prompt; don't open PRs
  unless asked.
- Don't fabricate citations; if a reference isn't in the repo's bib, ask.

## Project skills (`.claude/skills/`)

- `/run-benchmark` — run, analyse and record a benchmark; compares with the state doc.
- `/update-figures` — regenerate plots and swap them into the report and deck.
- `/lit-review <topic>` — cited research summary into `docs/research/`.
- `/wrap-up` — update `docs/PROJECT_STATE.md`, commit and push at session end.

## Agent bridge (Claude ↔ Codex) — `agent-bridge/`

Full protocol in `agent-bridge/README.md`.

- **When stuck or when papers/research are needed:** write a self-contained
  task in `agent-bridge/to-codex/task.md` (start from `task_template.md`),
  commit and push to the session branch, then tell the user: *"Task for Codex
  is pushed."*
- **The user then tells Codex:** "Check `agent-bridge/to-codex/task.md`,
  complete the research/coding task, and push the results to
  `agent-bridge/from-codex/`."
- **When the user says** "Pull the latest changes and read
  `agent-bridge/from-codex/` to continue": `git pull`, read the report,
  verify key claims (rerun code, check numbers and citations against sources),
  record outcomes in `docs/PROJECT_STATE.md`, and move the task and results
  to `agent-bridge/archive/<task-id>/`.
- One open task at a time. Codex results are claims until verified.
