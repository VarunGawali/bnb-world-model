# Project state

Last updated: 2026-12-08. Update this file at the end of every work session.

## 1. Where things stand

- **ICLR 2027 submission** (`paper/anonymous-submission.tex`) received ratings
  2, 1, 2 (reviewers Z9wQ, LPxe, u5bB). Main objections: small custom
  instances, weak baselines (no GCNN / PlanB&B), claims not supported by the
  evidence. An earlier submission also failed. The user decided **not to
  withdraw-and-forget**: the work continues toward a credible public result.
- **MTech report** (`paper/mtech_report.tex`) and **presentation**
  (`paper/MTP_Presentation_updated.pptx`, 28 slides) are updated to the
  corrected results, with constructive framing (positives first) and a
  current-goal slide.
- **Code:** the evaluation harness is fixed and trustworthy; the model has two
  known training flaws (§4) that explain why lookahead does not help.

## 2. Corrected results (all numbers valid)

Harness: `NeuralBnBSolver` / `ClassicalBnBSolver` after the time-limit fix,
checkpoint `phase4_final.pt`, generator seeds 0, 2, 3 (seed 1 was the dev
seed). **No method — SCIP included — proves optimality on any medium or hard
instance**, so everything is compared at equal time.

Metrics: primal gap = distance to the best solution any run found; proven gap
= distance to the run's own certified bound; primal integral = time-average of
primal gap; SGM nodes (shift 10) = throughput, not tree size.

**Medium (30 instances, 300 s)** — primal gap / proven gap / primal integral / SGM nodes

| Method | Primal | Proven | PI | Nodes |
|---|---|---|---|---|
| SCIP default | **0.73%** | 17.61% | — | 2,260 |
| SCIP branching-only | 1.00% | **17.05%** | — | 5,289 |
| Most-fractional | 3.20% | 17.87% | **0.043** | 4,645 |
| SB-1 / SB-4 / SB-8 | 3.51 / 3.48 / 3.81% | 18.04 / 17.59 / 17.76% | .047/.053/.056 | 4,660/3,492/3,140 |
| Policy (imitation) | 6.11% | 23.25% | 0.066 | 2,711 |
| + MF-blend | 4.47% | 18.72% | 0.054 | 1,960 |
| + Cuts (attn) | 6.44% | 23.62% | 0.070 | 2,201 |
| + Rollout (K=3) | 6.70% | 24.01% | 0.073 | 1,209 |
| + Rollout+Size (K=1) | 6.12% | 23.13% | 0.069 | 1,867 |
| Neural-Best | 4.41% | 19.05% | 0.056 | 1,612 |

**Hard (15 instances, 600 s)**

| Method | Primal | Proven | PI | Nodes |
|---|---|---|---|---|
| SCIP default | 2.82% | 34.31% | — | 1,343 |
| SCIP branching-only | 2.07% | 34.09% | — | 970 |
| Most-fractional | **0.81%** | **31.64%** | **0.019** | 2,307 |
| SB-1 / SB-4 / SB-8 | 1.79 / 2.49 / 2.86% | 32.46 / 33.79 / 34.09% | .028/.034/.043 | 1,830/588/465 |
| Policy (imitation) | 3.38% | 35.47% | 0.039 | 2,711 |
| + MF-blend | 1.95% | 31.91% | 0.029 | 1,566 |
| + Cuts (attn) | 3.36% | 35.53% | 0.038 | 2,297 |
| + Rollout (K=3) | 3.49% | 35.58% | 0.040 | 1,675 |
| + Rollout+Size (K=1) | 3.82% | 35.70% | 0.042 | 2,191 |
| Neural-Best | 1.69% | 31.73% | 0.028 | 1,509 |

**Cut-selection ablation (10 medium, seed 0):** random / highest-violation /
attention give proven-gap ratios 1.002 / 1.030 / 1.033 vs. no cuts, all
p > 0.2 — indistinguishable.

**Rollout-depth ablation (10 medium, seed 0):** K = 1/2/3 no better than the
policy; K = 3 significantly worse (p = 0.027). Not shown in report or deck
(user's choice).

**Positives to lead with:**
- Neural-Best beats imitation on proven gap on 29/30 medium and 15/15 hard
  instances (Wilcoxon p ≤ 1e-4).
- Hard tier: Neural-Best primal gap 1.69% beats SCIP (2.82 / 2.07%) and all
  SB variants (1.79–2.86%); proven gap within 0.1 pt of most-fractional;
  primal integral matches SB-1.
- Every returned solution independently verified feasible; no uncertified prune.

**Not yet run:** easy tier; `tools/dynamics_check.py`; equal-node analysis.
Raw JSONL results live only on the user's server (`results/rebuttal/`) —
ask for them to be committed (`git add -f`) for per-run plots/analysis.

## 3. The evaluation bug (fixed)

HiGHS `time_limit` is checked against a run clock that is cumulative over all
`run()` calls on one `Highs` object. Commit `7ea7822` passed the remaining
wall time as each LP's limit, so late LPs returned "time limit", were treated
as infeasible and pruned, the queue drained, and neural rows showed false
"100% complete". Fixed in `lp_backend.py` (limit offset by `getRunTime()`,
`LPResult.status`, cold retry), with pruning only on certified infeasibility
and "optimal" only when no open/unresolved node remains. Tests:
`tests/test_lp_status.py`.

## 4. Known issues

**Training flaws (explain why lookahead adds nothing; need one retrain):**
1. `Trainer.train_joint` (Phase 4) unfreezes everything incl. the encoder but
   has **no dynamics loss** (`p + 0.5v + 0.1i + 0.1 v_consist + 0.3s + 0.5c`),
   so the encoder drifts away from the latents Phase 3 dynamics learned. The
   paper's objective includes `0.5 L_dyn`.
2. `v_consist = mse(V(z_pred), V(z_parent).detach())` with no direction or
   history: trains the imagined child's value to equal the parent's, erasing
   the differences rollout needs to rank candidates.

**Bugs:**
- `scripts/train_highs.py` calls `load_weights_only(..., strict=False)` (also
  `scripts/prebuild_latent_cache.py`) but the function has no `strict`
  parameter → crash. So the committed script is not what produced the checkpoint.
- `neural_bnb._cut_beam` (~line 776) unpacks 3 values from `dynamics_step`,
  which returns 2 → crash in `cut_mode="latent"` (unused in reported rows).
- `bnb_wm/solver/bnb_solver.py` (old solver, still imported by
  `evaluate/ablation.py`, `smoke_test.py`, several scripts/tools): treats any
  non-feasible LP status as infeasible, counts child LPs as nodes (~3× counts),
  rebuilds every LP row by row. Never mix its numbers with the corrected harness.
- `tests/test_dataset.py`: 2 failures (KeyError `depths`). `gnn_smoke_test.py`
  fails ("step_full h shape") when collected by plain `pytest`.
- `rebuttal_runs.sh` git-clean check passes silently in a non-git folder.

**Reproducibility gaps:**
- `phase4_final.pt` has a split `var_dynamics` layout (`W_h/W_z/W_a/out`) and a
  trained `dynamics.h_cons_proj` (max |w| 0.153) that exist in no committed
  code. The loader converts the split layout exactly and drops `h_cons_proj`
  (affects rollout rows only). Origin never found.
- `collect_highs.py` (collector of the HiGHS-layout training data) is
  referenced but missing from the repo.
- `train_highs.py` hard-codes seed 42; results used `phase4_final.pt`
  (last epoch), not `phase4_best.pt`.

**Paper ↔ code mismatches** (documented in the report):
- Neural-Best = rollout depth 1 + MF blend 0.2 + size weight 1 + attention
  cuts; "Rollout" row = depth 3; all rows use best-bound node selection.
- Cut scorer is parameter-free attention blended with violation rank, up to
  10 cuts/node, depth ≤ 20 — not Eq. 21. Rollout picks argmax of the rollout
  score; Eq. 18 blending is not implemented.
- PolicyHead computes `v(W_q z ⊙ tanh(W_k h + W_z z))`, not Eq. 15;
  IntegralityHead gets raw (not normalised) depth / n_frac; training frac
  threshold 0.05 vs. solver 1e-4. Rollout keeps the root's fractional mask in
  imagined states.

## 5. Decisions

- Continue the project; no withdrawal. Honest results, constructive framing.
- No retraining was possible before the report deadline; retraining is now the
  first step of the next phase.
- Cut selection is de-emphasised (no measurable effect on the root pool).
- Rollout-depth ablation is kept out of the report/deck.
- Goal: finished, credible, public work — clean reproducible repo, open
  preprint with honest results, at least one clear positive result (also
  serves the user's AI/ML job search).

- **Lab PC (2026-12-08):** experiments run on a lab PC shared with the
  supervisor, reached over AnyDesk. **No Claude Code, SSH tools or system-wide
  installs there**, and nothing may touch the supervisor's files. Agreed
  workflow ("git bridge"): the user keeps a personal `git clone` in their own
  folder on the lab PC; Claude writes one self-contained script per experiment
  (writes only inside the repo folder, no sudo / `rm -rf`, prints its plan
  first), the user runs `git pull` + that script (long jobs under `nohup` or
  `tmux`) and pushes results with `git add -f results/...`; all analysis,
  plots, report and deck work happens in the cloud session.
- CPU-only work (classical/SCIP runs, analysis, small dynamics checks,
  imagined-diving prototyping) runs in the cloud session (4 CPUs, 15 GB, no
  GPU) once the checkpoint is pushed; only GPU work (retraining, full neural
  benchmarks) goes to the lab PC.

## 6. Plan

**Waiting on the user:** confirm a personal folder + `git` on the lab PC,
and the size of `checkpoints/highs_retrain/phase4_final.pt` (push it with
`git add -f` if under ~100 MB). Then the first script is a read-only
"set up clone and check environment" script.

**Next research direction: imagined diving** (learned primal heuristic).
Fix variables one at a time; between real LP re-solves, advance the state with
`dynamics_step_full` instead of solving an LP; track Set Cover row coverage
exactly; greedy repair + redundancy removal at the end guarantees a feasible
cover. Parameter `k` = imagined steps between real LPs (`k=1` ordinary learned
dive, `k=∞` fully imagined). Aim: good solutions fast (primal gap / primal
integral), not optimality proofs.

Steps:
1. Fix training flaws 1–2 and the crash bugs; retrain once (user's server).
2. Offline go/no-go: on ~50 instances record real dive trajectories; at depths
   1/3/5/10 compare predicted vs. true `z` (latent error), decision agreement
   and value error against a frozen-state baseline. Go if predicted states beat
   frozen ones on decision agreement at depth ≥ 3.
3. If go: `bnb_wm/solver/imagined_dive.py`; compare against greedy (Chvátal),
   LP diving, policy-with-frozen-state, SCIP heuristics at equal time.
4. Add a second problem class with harder feasibility (combinatorial auctions
   or capacitated facility location).
5. If no-go: write up as a controlled negative study (workshop / arXiv).

Other open items: easy-tier and dynamics-check runs; equal-node analysis from
anytime traces; per-run figures (need raw JSONL); GCNN and PlanB&B baselines;
release checkpoint + raw results.

## 7. Session log

- 2026-09 → 11: rebuttal work — diagnosed and fixed the time-limit bug, built
  benchmark/analysis tooling, ran corrected benchmark on the server, wrote the
  MTech report, full code read-through, updated the presentation, created this
  file and `CLAUDE.md`.
- 2026-12-01 → 08: added `CLAUDE.md`, this file, project skills
  (`/run-benchmark`, `/update-figures`, `/lit-review`, `/wrap-up`) and a
  personal cloud environment **bnb-world-model** whose setup script installs
  all dependencies (pick it when starting a session). Decided the lab-PC git
  bridge (§5). Revised CV points saved in `docs/notes/cv_points.md`.
- 2026-12-09: traced the collector, training phases, corrected solver, benchmark
  and report on revision `03580e7`. The five test modules covering LP status,
  rollout, sequence targets, checkpoint compatibility and neural search passed
  all 453 cases on CPU. This was a code review with no new research results.
- 2026-12-09: added [completion review](COMPLETION_REVIEW.md) with CPU
  counterexamples for Ecole cut reconstruction, feature layout, optional
  encoder gradient checkpointing, benchmark resume and certification checks.
  The proposed experiment gates are recommendations pending a new run.
- 2026-12-09: added the [branching and diving theory review](research/branching-and-diving-theory.md), with a checked four-variable Set Cover example and a proposed real-child scoring comparison.
- 2026-12-09: compared five published approaches with the [current dynamics and cut-selection paths](research/dynamics-and-cut-selection.md), including real-child and single-cut reference comparisons for a future run.
- 2026-12-09: merged the agent-bridge protocol with the two research commits
  and added the completion review to version control. The bridge queue was idle.
