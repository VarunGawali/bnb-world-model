# CutWorld — context brief (for a new assistant)

## Original motive
MILP solvers (SCIP, HiGHS) solve problems with Branch-and-Cut, making thousands
of decisions — which variable to branch on, which cuts to add, which node to
explore — with hand-designed rules. The best rule, strong branching, solves
extra LPs for every candidate, so it is very expensive. Existing learned
methods (e.g. Gasse et al.'s GCNN) score each decision from the current node
only; they never see the consequence of a decision.

**Hypothesis:** a learned *world model* can imagine the consequence of a
decision cheaply in latent space instead of paying for LP solves or ignoring
it. CutWorld jointly learns branching, cut selection and node scoring, with a
dynamics model predicting the child state after each candidate action, while
the solver stays exact (the model only chooses among always-valid options).

## What we built
- Bipartite constraint–variable graph encoder (3-layer GATv2, cross-attention
  readout) → per-variable embeddings + a global latent.
- Causal Transformer dynamics model: predicts the residual change of the latent
  (and of every variable embedding) after a branching action and direction.
- Heads: branching policy, value, subtree size, cost-to-go, leaf predictor,
  cut scorer.
- Four-phase training: imitation of strong branching → value → dynamics →
  joint fine-tuning, on ~6K Set Cover instances in three sizes.
- Exact Python Branch-and-Cut solver on HiGHS, classical baselines (most-
  fractional, reliability branching SB-1/4/8) in the same harness, SCIP as
  reference, and a parallel benchmark with paired statistics.
- Submitted to ICLR 2027 (rated 2, 1, 2; an earlier submission also failed).
  Reviewers: small custom instances, weak baselines (no GCNN / PlanB&B),
  claims not supported by evidence.

## What we found after the rejection
- **Evaluation bug:** HiGHS's LP time limit is cumulative across solves; late
  LPs hit it, were treated as infeasible and pruned, so neural runs looked like
  they "solved" instances. Fixed: prune only with a certificate, independent
  solution checks.
- **Corrected results** (Set Cover, 30 medium + 15 hard instances, 3 seeds,
  equal time — no method, SCIP included, proves optimality):
  - Blending the learned policy with fractionality ("Neural-Best") beats pure
    imitation on 29/30 medium and 15/15 hard instances (p ≤ 1e-4).
  - Hard tier: Neural-Best primal gap 1.69% beats SCIP (2.82%) and all
    strong-branching variants (1.79–2.86%); proven gap within 0.1 pt of
    most-fractional.
  - But simple most-fractional branching is still the best of our rules
    overall (hard: 0.81% primal gap), and SCIP is best at medium size.
  - The latent lookahead adds nothing (deeper rollout is worse); the deployed
    (parameter-free) cut-selection rule performs the same as random on the root
    pool; the trained cut head was never evaluated in the solver.
- Delivered an MTech report and presentation with these honest results.

## Bottlenecks / issues
1. **Training flaws** (why lookahead doesn't help):
   - the joint fine-tuning phase has no dynamics loss, so the encoder drifts
     away from what the dynamics model learned;
   - a value-consistency loss trains the imagined child's value to equal the
     parent's, erasing the differences the lookahead needs.
2. **Inference cost:** running the GNN + dynamics at every node means neural
   methods process fewer nodes in the same time.
3. **Evaluation scope:** one problem class (Set Cover), custom generator,
   nothing solved to optimality, no GCNN / PlanB&B baselines.
4. **Reproducibility gaps:** the checkpoint has a layer not in any committed
   code; the training-data collector script is missing; the committed training
   script crashes; an old duplicate solver remains in the repo.
5. **Practical:** training needs a GPU lab PC shared with the supervisor
   (reached by AnyDesk; nothing may be installed there), so experiments go
   through a git workflow; no retraining has been possible yet.

## Plan
- **Goal:** finished, credible, public work — clean reproducible repo, open
  preprint with honest results, at least one clear positive result (also for
  AI/ML job applications).
- **Step 1:** fix the two training flaws and crash bugs; retrain once.
- **Step 2 (go/no-go):** offline check that the dynamics model's predicted
  states track real ones over 1, 3, 5, 10 steps better than a frozen state.
- **Step 3 — new direction, "imagined diving":** use the world model as a
  learned primal heuristic. Fix variables one at a time and predict the next
  state with the dynamics model instead of solving an LP, then repair to a
  feasible solution. Aim: good solutions fast, not optimality proofs — which
  fits instances nobody solves to optimality. Compare with greedy, LP diving
  and SCIP heuristics at equal time.
- **Step 4:** add a second problem class (combinatorial auctions or facility
  location) and stronger baselines (GCNN, PlanB&B).
- **Fallback:** if the dynamics check fails, publish a controlled negative
  study ("do latent world models help branching?").

Full details: `CLAUDE.md` and `docs/PROJECT_STATE.md` in the repository.
