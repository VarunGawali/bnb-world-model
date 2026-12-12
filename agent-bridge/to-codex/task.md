# Task 2026-12-12-lookahead-scoring

Status: open
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session)

## Goal
Find out why ranking branching candidates by their **imagined children**
(learned latent dynamics + learned heads) is worse than the plain learned
policy, even now that the dynamics model fits well — and propose scoring
rules / training targets that should make lookahead help. Back proposals
with primary literature and with checks that can run on our existing data.

## Context (read first)
- `docs/PROJECT_STATE.md` §2: sections "Phase-4 retrain v2" and
  "Real-child dynamics check" (all numbers below are from there).
- `tools/real_child_check.py`: the experiment. At 99 parent nodes of easy Set
  Cover instances (200×400), a 5-candidate shortlist is ranked by
  (a) the policy logit, (b) **imagined** children: `model.rollout_candidate`
  (`bnb_wm/model/world_model.py`), depth 1, i.e. both children predicted by
  the dynamics model from the parent latent, (c) **real** children: the
  child LPs are actually solved and re-encoded, scored with
  `child_score = r̂ + γ·V − 1.0·S` (reward head, value head = normalised
  dual bound, subtree-size head), summed over the two children; infeasible
  child = fixed bonus 10. Judged by **regret in subtree work** (nodes with
  LP < optimum below the child, MF branching, optimum as cutoff).
- Results (mean regret, lower is better): MF 28.0, strong-branching oracle
  (product of the two children's LP gains) 15.5; joint-v2 checkpoint:
  policy **19.9**, imagined 26.5 (worse than policy, p < 0.001), real 23.3.
  So even with **real** child LPs the learned score loses to the policy and
  to the SB product rule.
- Dynamics fit (joint v2, held-out): latent prediction error 0.64× the
  "copy" baseline; per-variable error 0.026 vs 0.032 copy; bound head Huber
  0.003. Latents contracted (spread 0.10 → 0.065). Hard instances unseen.
- Earlier, child-outcome heads trained directly on real subtree work
  (`tools/child_outcomes.py`, `results/child_outcomes/`) also gave no
  significant gain over the policy (frozen phase-3 latents).
- Heads were trained on: value = normalised dual bound of the node,
  subtree size = node count under SCIP/HiGHS default order, reward = per-step
  dual-bound change. None is trained on *which child pair is better*.

## Task
1. Literature (primary sources, with links): how do model-based / lookahead
   methods score candidate actions when a learned model predicts outcomes,
   and why can accurate one-step models still give bad decisions? Look at
   least for: decision-aware / value-equivalent model learning (MuZero-type
   training of value/reward on decision-relevant targets), lookahead
   branching in MILP (combining two children's bound gains: product, min,
   linear, tree-size estimates), learned tree-size / bound-improvement
   predictors for branching, learning-to-rank for variable selection, and
   tree-MDP formulations of branching. Verify each paper exists and that
   the claim you cite is in it.
2. Diagnose our setup against that literature: which of these are likely
   culprits, and in what order? e.g. (i) sum of per-child values instead of
   SB-style product / min of gains; (ii) heads trained on state value, not
   on child-pair comparison; (iii) value/size targets dominated by depth or
   instance scale (rank must be within a node, not across nodes);
   (iv) the closed-child bonus scale; (v) latent contraction hiding child
   differences; (vi) anything else you find.
3. Propose ≤ 4 concrete fixes, each with: exact scoring formula or training
   target/loss, what data it needs (we have per-node trajectories with SB
   scores, children, subtree sizes — see `bnb_wm/data/datasets.py`), and a
   cheap offline check on `tools/real_child_check.py` outputs or a small
   extension of it (CPU, ≤ 1 h on 4 cores). Rank by expected gain / cost.
4. Optional, only if quick: implement the cheapest check as a function or
   script under `tools/` (do not change `bnb_wm/` or the solver), run it,
   report numbers.

## Deliverables
- `agent-bridge/from-codex/2026-12-12-lookahead-scoring-report.md`:
  summary (≤ 5 bullets), literature findings with links, diagnosis, ranked
  fixes with formulas and checks, open questions.
- Any script under `tools/` (optional, step 4) with its output under
  `results/lookahead_scoring/`.

## Constraints
- Primary sources only; no invented citations or numbers. Mark anything
  you could not verify.
- Do not modify files outside `agent-bridge/from-codex/`, `tools/` (new
  files only) and `results/lookahead_scoring/`.
- Run `PYTHONPATH=. python -m pytest -q tests` if code changes; report results.

## Done when
The report exists, every cited paper has a working link, and each proposed
fix has a formula, the data it needs, and a concrete offline check.
