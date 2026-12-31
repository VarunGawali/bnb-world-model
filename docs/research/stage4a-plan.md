# Stage 4A — analytical feasibility of optimisation-aware repair (DRAFT for approval; nothing run on CutWorld data)

Source: `docs/research/optimisation-mechanics.md` (user, 2026-12-31).

## 1. Verification of the note (2026-12-31)

Script: `tools/stage4_verify_math.py` (small random covering LPs, scipy
HiGHS). Not CutWorld data.

| Claim | Check | Result |
|---|---|---|
| Worked example: endpoints 1.50 / 1.25, interior 1.60 = child optimum | exact LPs + scan of y(t) | **confirmed** (max 1.60 at t = 0.10; child LP 1.60) |
| Dual-segment slope D′_child(0+) formula (§2) | vs finite difference, 248 random children (both sides) | **confirmed**, max error 1.8e-9 |
| Set Cover down-repair (x_k ← max x_k / C_i) is feasible and an upper bound | 1,346 random down children vs exact child LP | **confirmed**: 0 infeasible, 0 below the true gain; but loose, median H/g = 4.4 on these toys |

Analytical checks (by derivation):
- the basis-coordinate repair LP is exact substitution;
- V(t) is convex piecewise-linear with a zero subgradient at x_j;
- the least-energy QP displacement and the price-direction surrogate
  p_j = K⁻¹a/(aᵀK⁻¹a) follow from one Lagrange multiplier;
- CG from zero gives a multiple of a at iteration 1;
- at most one side can have a positive slope along a given ray;
- the PDHG ordering and step condition are standard.

All of these hold.

Not verified: the 15 literature citations (links not fetched).

## 2. Draft Stage 4A saved-data analysis (no fitting, no solver)

**Data:**
- descriptive rates: a frozen training sample, 1,000 parents per trajectory
  type from 1600–1639 (seeded);
- residual check: selection panel 1640–1644, against frozen G-rel (seed 1)
  centred log-product errors (no out-of-fold predictions exist);
- 1645–1649 untouched.

**Directions per candidate and side** (fixed in advance; prices only on rows
with y > 1e-9, nonnegativity kept by limiting α):
- (a) local: p ∝ a_j;
- (b) proposed: p_j = K⁻¹a / (aᵀK⁻¹a), with K = MMᵀ + λI and λ = 0.1;
  exact offline solve, plus a 2-iteration CG version, which is the
  deployable approximation;
- (c) reference: segments toward the previous 64 recorded duals (best over
  64).
- Equal budget: one direction per candidate-side for (a) and (b).

**Per direction:**
- the initial slope (verified formula);
- the exact 1-D concave maximum of D_child(α) over its feasible interval,
  found by evaluating every kink;
- lift L = max(0, max D − v);
- outcome class: slope ≤ 0, tiny first move (lift < 1e-4), or useful.

**Upper reference H:** up side c_j(1 − x_j); down side the verified repair.

**Metrics** (per instance):
- nonzero-lift rate;
- within-node distinguishing rate;
- L/g and (H − L)/g;
- validity: L ≤ g + 1e-4 and H ≥ g − 1e-4;
- pairwise ordering by L and by interval midpoint;
- interval dominance rate (a lower product above both rivals' upper
  products);
- the centred correlation of log(L + ε) with G-rel's centred residual;
- operation counts.

**Bar to justify Stage 4B** (for (b) as the CG-2 version):
- nonzero lift on ≥ 20% of candidate-sides;
- distinguishes candidates on ≥ 20% of nodes;
- residual correlation ≥ 0.10 on ≥ 4/5 selection instances;
- beats (a) on the residual correlation by ≥ 0.05, i.e. information beyond
  the local direction.

Otherwise the direction generator is dropped (note's stop rule). The H
interval is reported descriptively only.

**Cost:** offline. About 2k parents × 3 × 2 sides; a dense |P| × |P| solve
per parent (|P| ≲ 500). Minutes of CPU.

## 3. Refinements approved 2026-12-31 (committed before execution)

Saved-data analysis only: no tuning, training, collection or solver runs.
λ = 0.1, the data split and the thresholds are unchanged. Script:
`tools/stage4a_analyze.py`.

1. **Exact vs CG-2.** All four gates are reported separately for the exact
   direction and CG-2, together with their cosine similarity and achieved
   lifts. Interpretation:

   | Exact | CG-2 | Reading |
   |---|---|---|
   | pass | pass | informative and potentially affordable |
   | pass | fail | the mechanism is promising; the approximation is insufficient |
   | fail | fail | not enough evidence for this direction generator |
   | fail | pass | the approximation itself needs explaining |

   The formulation is not abandoned because CG-2 alone fails.
2. **Where the response breaks down,** per candidate-side and direction.
   - Recorded: initial slope; the first blocking event (a dual price reaches
     zero, another reduced cost reaches zero, several simultaneously, or
     none); α and lift at that event; maximum lift; and L/g.
   - Classes:

     | Class | Definition |
     |---|---|
     | 1 | slope ≤ 0 |
     | 2 | slope > 0 but max lift ≤ the nonzero threshold (immediate block) |
     | 3 | lift > threshold but L/g < 0.5 (saturation) |
     | 4 | L/g ≥ 0.5 (substantial recovery) |
   - The 1-D maximum is exact: D_child(y + αp) is concave piecewise-linear.
     Walk the sorted kinks (−r_i/h_i for free columns) and the price
     boundary α_max = min_{p_i<0} −y_i/p_i until the slope is ≤ 0.
3. **Residual correlation.**
   - Feature S^L_j = log max(L⁺_j, 1e-6) + log max(L⁻_j, 1e-6), centred
     within the parent.
   - Residual e_j = (S_j − S̄) − (Ŝ_j − mean Ŝ), with S the exact true log
     product and Ŝ from frozen G-rel (seed 1).
   - Pearson correlation over full parents, per selection instance.
   - Also reported: raw directional correlations (L_d vs g_d and vs
     g_d − ĝ_d) and the fraction of candidates with positive lift on both
     sides.
   - An undefined correlation (constant feature) counts as insufficient
     evidence, i.e. gate failed.
4. **Numerics.** float64 throughout, with r recomputed as c − Aᵀy from the
   stored float32 y. Predefined tolerances:
   - positively priced rows: y > 1e-6. Below 1e-9 is snapped to 0; between
     1e-9 and 1e-6 is borderline, counted and kept unpriced for (a) and (b).
   - zero reduced cost: |r| ≤ 1e-6, snapped to 0. Borderline 1e-7 to 1e-5
     is counted.
   - reconstruction error ε_t = |D_parent(y) − v_t|.
   - nonzero lift: L > max(1e-4, 10 ε_t). Lifts between 1e-4 and that
     threshold are reported as borderline.
   - validity: L ≤ g + 1e-4.
5. **Price support.**
   - Local (a) and proposed (b) directions live on the positively priced
     rows P.
   - Historical segments (c) use the full previous price vectors, so prices
     may move into rows that are currently unpriced. This extends the §16
     endpoint test to whole segments.
6. **Signs and budget.** Down child uses +p and up child uses −p, normalised
   so aᵀp = 1. One direction per side for (a) and (b); (c) is the best of
   the previous 64 recorded duals.
7. **Wording:** zero is in the **subdifferential** of the value function at
   the parent optimum; its ordinary derivative need not exist there.

## 4. Result (2026-12-31; exploratory, gates pre-committed)

Scripts: `tools/stage4a_analyze.py` → `results/stage4/stage4a_raw.json`, and
`tools/stage4a_report.py` → `results/stage4/stage4a_report.txt` /
`stage4a_summary.json`.

**Data and checks:**
- 11,925 parents: a 2,000-parent training sample plus all 9,925 selection
  parents.
- Reconstruction ε: median 9e-8, max 5.5e-7. So the 1e-4 lift threshold
  dominates and there are no borderline lifts.
- 2 borderline prices and 3,677 borderline reduced costs (out of about 12M).
- **0 validity violations**: every lift is ≤ the true gain.
- Kink walk validated against a brute-force grid (≤ 2e-6) and the slope
  against finite differences (≤ 1e-5).

**Gates** (selection 1640–1644; local direction's correlation undefined):

| Direction | Nonzero lift (≥ 20%) | Distinguishes nodes (≥ 20%) | Residual corr ≥ 0.10 on ≥ 4/5 | Beats local | Result |
|---|---|---|---|---|---|
| local | 0.000 | 0.000 | undefined (0/5) | — | FAIL |
| **exact** | **0.065 ✗** | **0.338 ✓** | **+0.194, 5/5 ✓** (0.16–0.21) | ✓ | **FAIL (coverage only)** |
| CG-2 | 0.000 | 0.000 | undefined | ✗ | FAIL |
| historical segments | 0.0001 | 0.0004 | +0.006, 0/5 | ✗ | FAIL |

- Decision table: exact fail / CG-2 fail → **insufficient evidence for this
  direction generator** under the pre-committed gate.
- The exact direction fails **only** on coverage, so the failure is
  partial.

**Where the response breaks down** (selection set; training sample the same):
- Local: 93% have no positive slope; the rest are blocked immediately
  (median lift at block about 1e-16), always by a price reaching zero.
- Exact:
  - 93.2% no slope; 0.3% immediate block; 6.5% saturation; 0% substantial;
  - first block: a dual price reaching zero 57%, another reduced cost
    reaching zero 43%;
  - median lift at the first block 3.6e-3;
  - nonzero lifts: median 0.004 (max 0.18), recovering a median **0.3%**
    of the true gain;
  - both siblings positive on only 0.01% of candidates. A lift is almost
    always one-sided (the up child).
- CG-2: no positive slope anywhere. Its cosine with the exact direction is
  only 0.57: two iterations do not approximate it.
- Historical segments: positive slope on 4 of 59,520. Interior points do
  not rescue the §16 negative result on this data.

**Reading:**
- Candidate-conditioned price rays almost never recover a meaningful part
  of the child gain. They are blocked at once by price or reduced-cost
  boundaries, roughly equally often.
- Whether the exact ray moves at all is still a weak indicator that the true
  log product exceeds G-rel's prediction (centred correlation 0.19 on 5/5
  instances). Raw L vs the directional residual is −0.16, so the signal is
  an indicator, not a magnitude estimate.
- The blocking mix (price zero vs reduced cost) is what a learned repair
  would have to model. One fixed direction cannot get past the first event.

## 5. Closure (2026-12-31, user decision)

**Stage 4A is closed as a failed pre-registered screen. Stage 4B is on
hold.** Two analysis caveats; neither changes the verdict:
1. **The "beats local" gate.**
   - The local direction's residual correlation is undefined (constant
     feature). The first report scored the exact direction's 4th gate as
     passed.
   - Under §3.3 it is **unestablished**. `tools/stage4a_report.py` is
     corrected and the report regenerated from the same raw output; the
     verdict is unchanged.
2. **Historical segments are not capped at α = 1.**
   - `child_eval` limits α only by dual nonnegativity, so it can evaluate
     the feasible ray beyond the historical point.
   - The maximum over the larger domain is an upper bound on the segment
     result, so the near-zero historical lift (positive on 4 of 59,520) is
     still conclusive, up to tolerances.

Also: the +0.194 residual correlation uses log max(L, 1e-6) with about 93.5%
zero lifts. It mainly measures whether a direction can move at all, so it is
not a basis for training.

Next: theoretical reformulation, `docs/research/stage4a1-reformulation.md`.
No experiments, training or solver runs.
