# CutWorld Stages 3–4 — summary of results (draft for the final documentation)

Drafted 1 January 2027. This consolidates the per-stage records in
`stage3a-plan.md`, `stage4a-plan.md`, `stage4a1-reformulation.md`,
`stage4a2-active-system.md`, `stage4a3-economic-events.md` and
`final-sprint.md`. Figures are as recorded there. The report and slides
are unchanged.

## What is established (positive)

- **Decision headroom exists and replicates.**
  - Exact one-step product strong branching over A-3's top-3 (SB3) improves
    gap closed at 1,000 nodes by **+0.50 to +0.71 points vs A-3** on three
    independent medium panels: 8/8, 4/4 and 4/4 instances. It is also
    positive at matched ordinary LP work.
  - It costs about 14.5 ms per child probe (5.6× wall time).
- **Hard-tier diving results.** See `PROJECT_STATE.md`: 4 of 4
  pre-registered claims pass vs SCIP at 600 s.
- **Exact LP-response decomposition.**
  - g = y·s′(own rows) + y·s′(other rows) + r⁺·Δx + r⁻·Δx holds on all
    595,500 collected children to 1.6e-7.
  - It is concentrated: about 17 rows or columns carry 90% of a child's
    gain.
- **Action-conditioned dynamics learn direction.**
  - The latent transition predicts the larger-gain child 91% of the time
    (shuffled-direction control 59%; always-up 83%).
  - Its error rises sharply for swapped children (+0.98 vs +0.07).
- **Relative (centred log-product) supervision matters.**
  - Offline regret recovery rises from 6–8% to 17–18% (C-rel 17.4%, G-rel
    17.9%, G-rel2 17.8%), beating the previous objective on 5/5 instances.
  - Calibration improves: predicted 0.18 vs realised 0.11, against 0.80 vs
    0.09 before.
- **Where the missing information is.**
  - Component oracles: replacing G's predicted *global* components (other
    rows and reduced-cost movement) with the truth raises offline recovery
    from 16% to **74–83%**. Own rows alone reach 27–34%.
  - Candidate-specific replacement pressure recalls about half of the
    slackening distant-row gain for down children at K = 32, twice random.

## What did not work (negative, all pre-registered or recorded before execution)

| Stage | Approach | Outcome |
|---|---|---|
| 2C | two-step planning objectives | all worse than one-step SB3 (−0.47 to −1.00 pts) |
| 3B | matched learned predictors (B–G) | 4.5–7.8% offline regret recovery; successor criterion failed |
| 3E Step 2 | selective learned SB on fresh seeds | G-rel + τ +0.05 pts (5/8), C-rel + τ −0.01; gate +0.35 FAIL |
| 4A | price-ray child dual bounds | 6.5% nonzero lift, 0.3% of gain; FAIL |
| 4A.1 | partial dual copying | 0% recovery up to 50 rows; dual response not compressible coordinate-wise |
| 4A.2 | hard active-set reconstruction | exact with the true set, but one error gives ≤ 12% mean recovery; dropped |
| Sprint S3 | entity-level economic scorer | about 1 ms in the solver, 2× over the 0.5 ms target |

## Mechanistic findings (theory, verified)

- A candidate's initial price-ray slope is blocked by the **fractional-sibling
  penalty**, not by degeneracy (at-bound zero-reduced-cost columns ≈ 0).
- The unregularised direction (B⁻¹ row) removes that penalty. Its
  breakpoint walk is then exactly the long-step dual ratio test, i.e. the
  Driebeek–Tomlin penalty measured in Stage 2A at about 1/120 of the gain.
  Each child needs about 99 dual simplex pivots.
- Dual changes are dense (about 160 rows) but structurally sparse:
  - null-space dimension about 37;
  - Δr on parent-fractional columns is confined to the columns that leave
    the fractional set.

## Honest status of the central claim

- **Learned strong branching:** offline gains replicate, but no solver-level
  improvement over A-3 passes the pre-registered gate.
- **World-model contribution:** not attributed. Every structured latent arm
  ties its matched direct control: G vs C, G-rel2 vs C-rel, turnover probes
  all below threshold.
- **Efficiency:** not reached. Exact SB3 is the only method that closes the
  gap, at a 5.6× wall-time cost.

## Bugs found and fixed during Stages 3–4

- **G's component head** was supervised on s.d.-scaled targets while its
  sum was supervised in raw units.
  - Fixed as G-rel2.
  - Components are now calibrated; decisions are unchanged.
- **Stage 4A report:** an undefined-correlation gate was scored as passed.
  Corrected to "unestablished"; the verdict is unchanged.
- **BLAS thread oversubscription** in a Stage 4A.1 analysis script. Fixed
  with `bnb_wm.threads.limit()`; it affected run time only.

## Final world-model investigation (in preparation)

`stage5-economic-transition.md`: an asymmetric economic transition model.
- Up children: aggregate. Down children: entity-level with replacement
  pressure.
- Compared against a matched direct predictor given identical information.
- Three separated claims; selection bias of entity labels quantified and
  handled through unbiased aggregate supervision.
- **Result:** EW failed every pre-registered claim against its matched
  direct control DP (offline recovery 21.4% vs 44.6%). The architecture
  investigation is closed with no solver runs.
  - No independent structured world-model contribution within the tested
    design.
- **Positive, non-pre-registered:** the new LP-entity information lifts a
  direct predictor from 17.4% (C-rel) to 44.6% offline recovery.
- Test suite: 534 pass, 2 known failures (`tests/test_dataset.py`).

## World-model-assisted training (Stage 6 feasibility)

- Frozen EW representations and predictions carry no linearly detectable
  information about DP's errors: no better than random features of the
  same width.
- EW's and DP's errors are 0.88 correlated, and an optimal ensemble adds
  ≤ 0.3 points.
- A matched, inference-identical design with sham-teacher controls is
  drafted but not run (`stage6-wm-assisted-training.md`).

## Interventions beyond branching (Paths E, B, D)

- **Root parity cuts (E3):** never improved equal-time progress on either
  tier and cost up to 3.9× LP time; deprioritised. A policy-disruption
  confound on hard is noted.
- **Historical-basis retrieval (B + D):** the parent basis is already
  optimal among available bases (hindsight −0.4% / −2.7%); closed.

## Final confirmations (2 January 2027)

- **Cuts with the encoder isolated (E3.1):** hiding the cuts restores
  baseline performance, with no cut benefit.
- **DP solver confirmation:** passes the quality gates (+0.39, 8/8, 52% of
  SB3 headroom) but fails on overhead (1.58 ms) and loses at equal wall
  time.
- See `final-verdict.md`.
