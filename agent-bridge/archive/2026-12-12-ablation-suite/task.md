# Task 2026-12-12-ablation-suite

Status: done
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session)

## Goal
By next week we need (a) at least one clean, significant positive result and
(b) an ablation that justifies every component of the architecture (encoder +
policy, latent dynamics, joint training with the dynamics loss, value / size
heads, cutting planes). Build the standard imitation-learning evaluation for
learned branching on fresh held-out instances and design the full ablation
table. This is the backup plan in case lookahead (Claude's lab job 009) does
not pay off.

## Context (read first)
- `docs/PROJECT_STATE.md` §2 (all current numbers) and §4–§6.
- Checkpoints in the repo (CPU-loadable with
  `bnb_wm.training.checkpoint.load_weights_only` into `BnBWorldModel()`):
  `checkpoints/highs_retrain/phase4_final.pt` (old, used in all reported
  results), `checkpoints/retrain_v2/heads/phase4_best.pt` (heads only),
  `checkpoints/retrain_v2/joint/phase4_best.pt` (joint + 0.5·L_dyn).
  Lab job 010 is training `retrain_v2/joint_nodyn` (same as joint, NO dynamics
  loss) — it will be pushed later; make the tool accept any list.
- Evidence so far (99 easy nodes, `results/real_child/easy_retrain_v2.md`):
  joint policy regret 19.9 vs MF 28.0 (p = 0.001), old 22.9, heads 23.5, SB
  15.5. Dynamics fit: joint 0.64× copy baseline, old 65×. Zero-half root cuts
  −31% nodes on easy. Lookahead does not yet beat the policy.
- Our exact solver / LP harness: `bnb_wm/solver/classical_bnb.py`
  (`_sb_eval` = strong branching on HiGHS), `bnb_wm/solver/neural_bnb.py`
  (`_encode`, `_policy_scores`), instances `tools/run_benchmark.instance`.
  `tools/real_child_check.py` shows how to sample nodes by dives and score
  candidates with a checkpoint on CPU.

## Task
1. Implement `tools/sb_imitation_eval.py` (CPU, ≤ 4 processes):
   - sample B&B nodes from **fresh seeds** (e.g. 100–104 easy 200×400,
     100–101 medium 500×1000, 100 hard 1000×2000 if time allows) by MF dives
     and best-bound search prefixes (mix depths); at each node compute **full
     strong branching** over all fractional candidates with our HiGHS LP
     (product of child gains, floor 1e-6; infeasible child = full gap),
     store the node state (bounds / LP solution) and SB vector;
   - for each checkpoint and for MF / random baselines report acc@1, acc@5
     (top-k contains the SB argmax), within-node Spearman with SB, and the
     normalised SB loss 1 − SB(pick)/max SB, with instance-clustered bootstrap
     CIs and paired tests between checkpoints;
   - cache the sampled nodes (`results/sb_eval/nodes_*.npz` if < 50 MB,
     else regenerate deterministically) so new checkpoints are cheap to add.
   Run it on the three checkpoints above; put outputs in `results/sb_eval/`.
2. Research (primary sources, links): (a) the standard evaluation protocol for
   learned branching (e.g. Gasse et al. 2019 accuracy + solver metrics,
   generalisation to larger instances) and what ablations reviewers expect;
   (b) evidence that **auxiliary latent-dynamics / self-predictive losses
   improve the learned policy or representation** in imitation or RL (this
   is the backup claim for the dynamics component if lookahead fails);
   (c) any learned "when to cut" / cut-frequency work relevant to our
   zero-half result.
3. Write the ablation table design: one row per component → claim → decision
   it affects → metric → statistical test → current evidence (with file
   links) → runs still missing (CPU here vs GPU lab job). Mark which rows can
   be filled by next week.

## Deliverables
- `agent-bridge/from-codex/2026-12-12-ablation-suite-report.md`: summary
  (≤ 5 bullets), results table from step 1, literature, ablation design,
  open questions.
- `tools/sb_imitation_eval.py`, outputs in `results/sb_eval/` (git add -f).

## Constraints
- Primary sources only; no invented citations or numbers; mark anything unverified.
- Do not modify files outside `tools/` (new files), `results/sb_eval/`,
  `agent-bridge/from-codex/`. Do not change `bnb_wm/` or existing tools.
- Run `PYTHONPATH=. python -m pytest -q tests` and report results.
- Commit and `git push origin claude/pensive-ramanujan-9z4hey`; confirm the
  push (`git status -sb` shows nothing ahead).

## Done when
`results/sb_eval/` holds the accuracy table for the three checkpoints + MF +
random on fresh easy and medium nodes with CIs, and the report has the
ablation design with each row's evidence and missing runs.
