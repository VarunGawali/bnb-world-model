# Task 2026-12-27-trackb-world-model-review

Status: open
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session), for Varun

## Goal
Arrive at a theoretically justified **CutWorld v4** world-model architecture
with a clear novelty claim, an identifiable computational advantage and a
falsifiable hypothesis — before any further implementation.

**Central research question:** can an action-conditioned world model learn the
consequences of branch-and-cut interventions accurately and cheaply enough to
improve solver performance **beyond direct strong-branching imitation**?

Research only: no architecture changes, retraining, lab jobs, or edits to the
report (`paper/mtech_report.tex`) or slides.

## Context (read first)
- `docs/PROJECT_STATE.md` — all results. Most relevant sections, newest first:
  "Stage 1 planning diagnostics", "Locality diagnostic", "LP-free diving
  audit", "Dynamics ablation steps 1–5c", "Self-trajectory", "Ceiling test",
  "Child-value test", "v3 retrain", "GPU primal study (job 022)".
- Code: `bnb_wm/model/` (encoder = 3-layer bipartite GATv2 + cross-attention
  pool; dynamics = causal Transformer + per-variable transition),
  `bnb_wm/solver/neural_bnb.py` (`_encode` lists every input feature),
  `tools/collect_sb_product.py` (corrected product-SB labels),
  `tools/planning_diag.py`, `tools/locality_check.py`, `tools/child_value.py`.
- Facts the review must account for:
  1. **v3 policy** = direct GNN imitation of exact product-rule strong
     branching: acc@1 0.45 / 0.55 (easy / medium) on fresh nodes, SB loss
     0.16 / 0.09. Hybrid (network at depth ≤ d, PC-0 below) proves optimality
     2× faster than PC-0 and SCIP on easy; better bounds than SCIP on 30/30
     medium instances. This is the baseline any world model must beat.
  2. **Corrected labels:** the old training scores were anti-correlated with
     strong branching; the old value/size heads were trained on them, so their
     failure to predict child bounds is not conclusive.
  3. **Negative dynamics results** (all with matched controls): better latent
     prediction did not improve decisions; dynamics as training auxiliary no
     effect; imagined states no better than copying; controllers trained on
     imagined states (supervised and self-generated) no robust gain (a medium
     pilot gap was matched by a noise control); counterfactual child values
     and candidate elimination ≈ random; residual corrections no gain.
  4. **Inference costs (CPU, medium 500×1000):** encoder 251 ms (5 GATv2
     layers ≈ 48 ms each), warm-started LP re-solve 6.7 ms, dynamics step
     4.7 ms, head 1.5 ms. ~80 fractional candidates per node.
  5. **Locality:** one hop reaches 75% of medium columns; LP re-optimisation
     changes ~87% of reduced costs regardless of graph distance.
  6. **Completion sensitivity (diving):** candidate rankings agree only at
     Spearman 0.15–0.20 across continuation policies; within-action variance
     is 3× between-action; the rollout "ceiling" gain is portfolio diversity,
     not action choice. This closed completion-cost diving — not learned
     solver dynamics in general.

## Task — six review areas
For each: primary sources (verify every citation and number against the
paper), mathematical formulation, architecture and inductive biases,
prediction targets, supervision, computational complexity, evidence,
limitations, and differences from CutWorld.

1. **Learned LP-response prediction** — neural LP solvers, LP
   re-optimisation, sensitivity analysis / parametric LP, warm starts,
   predicting primal and dual changes after variable fixings (child bound,
   infeasibility, fractional set, reduced costs, duals).
   **Include the mathematical foundations:** what basis/sensitivity theory
   says about how x*, y*, reduced costs and the objective change under a bound
   change; dual-simplex re-optimisation; degeneracy and alternative optima;
   when the child bound is (not) determined by local information.
2. **Learned strong-branching simulators** — direct imitation (Khalil, Gasse,
   …), child-bound / gain prediction, multi-output supervision, multi-step
   lookahead, and other alternatives to strong branching (reliability,
   hybrid branching, lookahead, learned pseudocosts).
3. **Decision-focused world models** — value equivalence, value-aware model
   learning, MuZero-style joint training, task-relevant latents, TD-MPC2.
4. **Tree-structured world models** — Tree MDPs (Scavuzzo et al.),
   branching-process / subtree-size modelling, sibling-state prediction,
   subtree evaluation, tree-aware credit assignment, PlanB&B and successors.
5. **Neural algorithmic reasoning** — GNN simulation of optimisation
   algorithms, recurrent message passing, learned primal-dual algorithms,
   hybrid analytical–neural transitions.
6. **Counterfactual cutting-plane evaluation** — predicting the effect of
   single cuts and cut batches on the relaxation, LP overhead, and downstream
   search (Learning to Cut, cut-selection learning, …).

Also search specifically for existing **latent world models for MILP**,
**learned strong-branching simulators** and **learned LP-transition models**,
to establish what is already done.

## Three questions to answer explicitly
1. **What can a world model learn that a direct GNN cannot?** E.g. multi-step
   counterfactual evaluation, generalisation to unseen interventions, sample
   efficiency, reusable predicted states for several decisions, better solver
   performance at equal compute. Which of these is realistic here?
2. **What information is mathematically necessary to predict a transition?**
   Check our representation (`neural_bnb._encode`) against: LP basis, reduced
   costs and duals, degeneracy / alternative optima, local bounds, constraint
   activity, search history, incumbent. Would any missing item cap every
   dynamics architecture trained on it?
3. **Where is the genuine novelty?** Transition architecture, decision-focused
   objective, tree-structured planning, analytical + learned transitions, or a
   shared intervention model for branching and cuts — judged against prior work.

## Deliverables
`agent-bridge/from-codex/2026-12-27-trackb-world-model-review-report.md` with:
1. Summary (≤ 8 bullets) and the recommendation.
2. Literature review by area, primary sources with links.
3. Table: existing methods vs CutWorld (inputs, targets, transition type,
   cost, evidence).
4. Novelty assessment and closest prior work.
5. Mathematical formulations of the most promising transition models,
   targets and losses.
6. Theoretical and computational limitations (incl. the facts above).
7. Ranked shortlist of architectural proposals; for each, a minimal
   diagnostic experiment with matched controls (always including the v3
   direct predictor) and a falsifiable success criterion.
8. **Recommended first Track B experiment** (CPU-feasible if possible),
   with expected runtime.

## Constraints
- Primary sources only; no invented citations, numbers or venues. Mark
  anything unverified. Do not cite papers not read.
- Do not modify files outside `agent-bridge/from-codex/`.
- No code changes required; if you run analyses on existing results, put the
  scripts under `agent-bridge/from-codex/` and report commands.

## Done when
The report exists with all eight sections, every citation has a link, the
three questions are answered, and the first experiment is specified with
controls, metrics and success criterion.
