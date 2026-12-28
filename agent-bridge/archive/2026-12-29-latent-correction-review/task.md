# Task 2026-12-29-latent-correction-review

Status: open
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session)

## Goal
Literature basis (and novelty check) for the next CutWorld world-model step:
keeping v3's per-variable graph embeddings usable deep in the B&B tree without
re-running the GNN encoder at every node. Decides how to design a
policy-preserving, observation-corrected dynamics model (no training yet).

## Context
- Read `docs/PROJECT_STATE.md` (entries "CPU test 2 — macro-action headroom"
  and the CPU test 3 entry if present) and `results/latent_prop/preregistration.md`.
- Finding so far (medium Set Cover, 1,000 nodes, CPU): v3 policy at every depth
  closes +1.16 pp more of the gap than the depth-6 hybrid (10/10), but the GNN
  encoder costs ~200 ms/call and is 89% of runtime. Lazy dynamics propagation on
  candidate rows costs 2–13 ms. Smoke results (not final): predicted embeddings
  have cosine 0.989 to fresh ones but agree with fresh v3's choice only ~20% of
  the time after one step (copying the parent: 25%). Real variable embeddings +
  predicted global latent z ≈ fresh decisions; predicted variable embeddings +
  real z ≈ wrong decisions → the per-variable embeddings carry the error.
  Centred policy-logit error predicts disagreement (AUC ~0.69); embedding MSE /
  cosine do not (~0.46).
- Candidate architecture: predict H̃_{t+1} = F(H_t, z_t, a_t), then correct with
  the child LP's exact observations O_{t+1} (x, reduced costs, bounds,
  fractionality, objective change): Ĥ = H̃ + G(H̃, O); frozen v3 policy on Ĥ.
  Losses: reconstruction + policy distillation (+ ranking, SB-regret,
  multi-step). Required control: same G with copied embeddings and no dynamics.

## Task
Research, in this priority order, primary sources only:
1. **Decision-aware / value-equivalent world models**: models trained so the
   downstream policy/value is preserved rather than the observation (e.g.
   value-equivalence, decision-aware model learning, MuZero-style latent
   models, policy-distillation losses for dynamics). What losses work, and
   evidence that reconstruction accuracy ≠ decision accuracy.
2. **Incremental / dynamic GNN inference**: updating node embeddings after
   local graph or feature changes without full message passing (incremental
   or streaming GNN inference, cached-embedding reuse, k-hop recomputation).
   Which is applicable when a B&B child changes one bound and the LP solution
   (features change on many nodes, graph unchanged)? Expected cost vs full pass.
3. **Observation-conditioned latent correction / learned filtering**: learned
   Kalman / predict-correct state-space models, residual correction of
   predicted latents with partial observations.
4. **Multi-step representation distillation** to limit error accumulation.
5. **ML-for-MIP prior art** closest to this: reuse of GNN embeddings across
   B&B nodes, cheap per-node feature updates, hybrid GNN-at-top / cheap-below
   branching (e.g. Gupta et al. 2020 "Hybrid models for learning to branch"),
   PlanB&B and any other latent-tree models. State precisely what is and is
   not novel about "dynamics-propagated + LP-corrected variable embeddings for
   deep-node branching".
6. Propose a ranked shortlist (≤ 3) of minimal CPU-feasible experiments that
   follow from the literature, each with its matched control.

## Deliverables
- `agent-bridge/from-codex/2026-12-29-latent-correction-review-report.md`:
  summary (≤ 5 bullets), findings per topic, novelty assessment, ranked
  experiment shortlist, sources with links (arXiv/DOI), open questions.

## Constraints
- Primary sources only; no invented citations, numbers or venues. Mark
  anything unverified.
- Do not modify files outside `agent-bridge/from-codex/`. No training, no
  GPU jobs, do not touch the report or slides.

## Done when
The report exists, every cited paper has a working link, and the novelty
section names the closest prior work for each component.
