# Task 2026-12-29-wm-formulation

Status: open
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session), at the user's request

## Goal
Find a world-model **prediction target** that gives the solver information it
does not already have at decision time. Rank candidates by whether a cheap CPU
test could falsify them against the new confirmed baseline (A-3). The output
decides whether and how the world-model track continues. It is research only:
no training, no architecture.

## Context
Read `docs/PROJECT_STATE.md` §2 first; it holds all numbers. The key facts are
below.

**New baseline (A-3, frozen as the best confirmed branching configuration):**
- How it works: v3 on fresh encodings at depth ≤ 3. Below that, a direct
  scorer uses the depth-3 ancestor's cached embedding plus the current LP
  observation. There is no dynamics.
- Result: beats the deployed hybrid (v3 ≤ 6, PC-0 below) on 10/10 fresh
  medium instances, controlled single-thread.
  - LB @ 120 s: +2.21 pt of initial gap.
  - +20% nodes.
  - Better at matched nodes too: +1.15 pt at 1,000 nodes.
- Files: `results/latent_corr/anchor_solver_confirm_analysis.txt` and the
  pre-registration `anchor_solver_preregistration.md`.
- Revalidation vs PC-0 and SCIP is running.

**What failed. A new proposal must not reproduce these under another name:**
1. **Imagined states for diving.** Imagine vs copy is n.s. or worse. Better
   reconstruction did not give better decisions (dive-trained dynamics).
2. **Controllers on imagined states, crossed supervision, and residual
   controllers.** All n.s. The medium pilot's gain vanished under a noise
   control.
3. **One-step completion-cost labels.** Continuation randomness is about 3×
   the between-action variance (planning diagnostics). The ceiling gain comes
   from portfolio diversity, not from identifying the better first action.
4. **Child-value and work heads** (subtree size, cost-to-go) on real or
   imagined children. Within-parent ranking ρ ≈ 0, so they do not beat the
   policy.
5. **Candidate elimination by models.** No better than a random pair.
6. **Dynamics loss as an auxiliary for the policy.** No benefit (jobs 018–020).
7. **Graph locality / incremental encoding.** LP changes are global: about 87%
   of reduced costs change regardless of distance.
8. **LP-free diving.** A dynamics step costs about as much as the LP it would
   replace.
9. **Persistence of one early branching intervention.** None; early winners
   do not predict 2,000-node winners (CPU test 1).
10. **Adaptive macro-switching between policies.** Zero headroom: the
    strongest fixed policy wins every instance. Ordering is monotone in policy
    strength (CPU test 2).
11. **Cut interventions on medium/hard.** The whole root pool moves the bound
    by about 1% of what 2,000 nodes of branching do.
12. **Latent propagation and correction** (copy / pretrained dynamics / random
    dynamics / new transition, each + LP-observation correction G), in
    Phase A, Stage A/B, Stage 0 offline at anchor depths 0–6, and Stage 2 in
    the solver. Pretrained dynamics ≈ copy ≈ random dynamics everywhere, and
    worse than copy in the solver:
    - C − B −0.49 (2/8);
    - C − D −0.57 (0/10);
    - C − R −0.07 (5/5).

    Note: this dynamics received the true post-action LP observation, i.e.
    it reconstructs, it does not predict.

**The only demonstrated decision headroom:**
- Exact product strong branching over v3's top-5 (child LP bounds, which
  cannot be observed before solving) beats v3 at matched nodes: +0.26…+0.90 pt
  of initial gap, 10/10, p = 0.002.
- It costs about 2× v3's wall time. Fresh-v3 SB regret is 0.15, against 0 for
  SB itself.
- v3 already imitates product SB.

The user's framing (2026-12-29): the current dynamics model sees the LP
solution *after* the action. The original motivation was predicting
consequences *before* an action. The core issue is likely information
redundancy: given cached embeddings plus the actual LP solution, dynamics adds
nothing. Before branching, the solver has the graph, the current LP solution
and cached embeddings. It does not have child LP solutions, future
feasible-region changes, tree development, future work or future incumbents.

## Task
Survey four directions, each against the facts above:
1. **Counterfactual world models.** Predicting outcomes of unexecuted actions
   in B&B / combinatorial search, and when that beats a direct action-value
   model with the same inputs and labels.
2. **Value-equivalent / decision-aware dynamics** (e.g. value-equivalence,
   MuZero-style and related work). What is the *minimal* future information
   sufficient to improve a decision here? Is it more than the SB score v3
   already imitates?
3. **Probabilistic search-tree dynamics.** Predicting distributions of future
   search outcomes (bound trajectory, work quantiles) instead of a point
   state. Account explicitly for failures 3, 9 and 10: high continuation noise
   and no persistence.
4. **Algorithmic reasoning / structural supervision.** Can MILP structure
   (Set Cover duality, LP sensitivity, reduced-cost fixing, propagation,
   dual-ascent bounds) give a cheap *pre-action* target that is exactly or
   approximately computable and not already available to A-3? Cover cheap
   approximations of child LP bounds (one dual-simplex pivot, tableau-row
   estimates) in particular, and state how they differ from pseudocosts and
   from the 2026-12-27 Track B sibling-response proposal (archive).

For each candidate target, state:
- (a) what information it adds beyond A-3's inputs;
- (b) which numbered failure it risks repeating, and why it would not;
- (c) a ≤ 1-hour CPU falsification test against A-3 at matched nodes **and**
  matched wall time, with an upper-bound / oracle version run first, as the SB
  oracle above was;
- (d) the closest prior art and the honest novelty margin.

Eliminate proposals that only rename a failed experiment, and give the reason
for each elimination. Rank the survivors. "No target clears the bar; report
the redundancy result as the finding" is an acceptable answer. If it is the
answer, sketch how to state it rigorously, e.g. as an information-theoretic
or decision-sufficiency argument checked by the existing experiments.

## Deliverables
- `agent-bridge/from-codex/2026-12-29-wm-formulation-report.md` with:
  - a summary (≤ 5 bullets);
  - the elimination table (proposal → failure it repeats);
  - the ranked shortlist with (a)–(d) for each;
  - sources with links;
  - open questions.
- Optional: small analysis scripts over existing `results/` files, under
  `agent-bridge/from-codex/`.

## Constraints
- Primary sources only. No invented citations or numbers. Mark anything you
  could not open as unverified.
- Use project numbers only from committed files, with file links.
- Do not modify files outside `agent-bridge/from-codex/`. No training, no
  solver runs longer than a few minutes, no lab jobs.
- Reserved instances 760000+ stay untouched. 750000–750093 are used; propose
  new dev seeds ≥ 750100.

## Done when
- The report exists.
- Every proposal is mapped against failures 1–12.
- Each surviving target has a concrete oracle-first CPU test against A-3.
