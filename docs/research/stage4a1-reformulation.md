# Stage 4A.1 — theoretical reformulation of the branching response (no experiments)

31 December 2026. Follows the Stage 4A closure (`stage4a-plan.md` §4–§5)
and the user's hypothesis: the quadratic direction optimises the wrong
geometry. Only existing logged statistics are quoted.

## 1. Setting

- Parent LP: min cᵀx, Ax ≥ b, l ≤ x ≤ u, with optimum v and dual y ≥ 0.
- r = c − Aᵀy, slack s = Ax − b.
- Child side (j, d): box I′ with x_j fixed to d.
- Child dual function:

      D_c(y′) = bᵀy′ + Σ_i min_{t∈I′_i} r_i(y′) t

  It is concave and piecewise-linear, D_c(y) = v, and max_{y′≥0} D_c = v + g.

## 2. Positive initial slope always exists when the gain is positive

**Proposition 1.** If g > 0, then p* = y*_c − y (with y*_c an optimal child
dual) is a feasible direction with D_c′(y; p*) ≥ g.

*Proof.* Concavity gives
D_c(y + p*) ≤ D_c(y) + D_c′(y; p*), so D_c′(y; p*) ≥ (v + g) − v = g.
Feasibility holds because y + αp* ≥ 0 for α ∈ [0, 1]. ∎

Every collected child has g ≥ 0.01 (Stage 3A). **So the 93.2% no-slope rate
measures the constructed direction, not the mechanism.** An ascent direction
exists for every candidate-side.

## 3. What the steepest initial slope is — and what it costs

**Proposition 2 (Danskin).** Let X*_c(y) be the set of minimisers of
cᵀx + yᵀ(b − Ax) over I′: every x_i with r_i ≠ 0 is fixed at its bound;
columns with r_i = 0 are free in their box. Then

    D_c′(y; p) = min_{x ∈ X*_c(y)} pᵀ(b − Ax).

Expanding, with h = −Aᵀp, gives the verified slope formula (Stage 4A
§2): direct benefit (d − x_j)h_j minus sᵀp minus the one-sided penalties
w_i(h_i) over i ∈ Z \ {j}, where Z = {i : r_i = 0}:
- free fractional x_i: w_i(h) = x_i h⁺ + (1 − x_i) h⁻;
- degenerate column at 0: w_i(h) = h⁻;
- degenerate column at 1: w_i(h) = h⁺.

**Proposition 3 (slope cap).** Normalise h_j = ∓1 (down / up). Then
sᵀp ≥ 0 and every w_i ≥ 0, so

    D_c′(y; p) ≤ x_j (down)   or   1 − x_j (up),

and the first-step lift is at most this cap × α_block. One direction cannot
recover more than this before its first blocking event.

**Proposition 4 (the best direction is a phase-1 LP on the optimal face).**
- Cone: p free on rows with y_i > 0, p ≥ 0 on rows with y_i = 0.
- By minimax over this cone and the compact X*_c, max_p D_c′(y; p) > 0 iff
  the face system has no solution:

      x ∈ X*_c(y),  (Ax − b)_i = 0 where y_i > 0,  (Ax − b)_i ≥ 0 where y_i = 0

  i.e. iff y is not optimal for the child.
- A steepest direction under a box trust region is the Farkas certificate,
  an LP over the |Z| face columns and m rows.

**Consequence.**
- The exact steepest direction is a reduced LP, smaller than the child
  (non-face columns stay fixed) but of the same kind.
- On this generator |Z| is at least |F| (121–161 fractional columns in the
  smoke parents) plus degenerate nonbasic columns, with 500 rows.
- Computing it per child is reoptimisation work, not a cheap feature.

## 4. Why the quadratic surrogate fails (hypotheses, untested)

The Stage 4A direction minimises Σ_{k∈F\j}(a_kᵀp)² + λ‖p‖². Against
Proposition 2 it differs in three ways:
1. **Asymmetry.** The true penalty weights a rise in r_k by x_k and a fall
   by 1 − x_k. The quadratic is symmetric. The user's example shows the
   preference can reverse.
2. **Degenerate nonbasic columns are ignored.** Columns with r_i = 0 at a
   bound are outside F, so the quadratic never sees them. Each still charges
   a full one-sided penalty (h⁻ at 0, h⁺ at 1).
   - Covering LPs are typically highly dual degenerate, so this omission may
     dominate.
   - First check if approved: count |Z \ F| per parent and evaluate the
     slope with only those terms. Saved data; minutes of CPU.
3. **Up and down share one direction (±p).** Proposition 4's directions
   are side-specific: the cones and the active penalty branches differ.

## 5. How far is the child from the first event? (existing logs)

- The Stage 3A probes, warm-started from the parent basis, used
  **98.7 dual simplex iterations per child** on average (1,016,626 per
  11,910 probes on a check instance; 595,500 probes overall).
- Mean time 14.5 ms per probe on the separate HiGHS instance.
- Each iteration is one active-set change (one blocking event).
- So the full child response is about 100 face changes, and Stage 4A only
  measured the first.
- A learned "propagation" step therefore has to compress about 100 pivots.
  The time budget is 0.5 ms against about 14.5 ms per exact probe, or
  about 2.4 ms per side for six children if fully amortised.

## 6. Reformulation that keeps the world-model role and the budget

The analysis points away from simulating pivots and towards **predicting
the child's dual state directly, evaluated exactly**.

**Learned child prices with certified evaluation.**
- A network predicts ŷ_c ≥ 0 (e.g. y + a predicted correction on the
  candidate's neighbourhood).
- By weak duality, L̂ = D_c(ŷ_c) − v is a **valid lower bound** on the
  child gain for any output.
- D_c costs one sparse Aᵀŷ product plus a box minimum: O(nnz(A)) ≈ 25k
  multiply-adds per child, about 150k for six. That is the same order as
  the existing feature code, so it plausibly fits the budget (unmeasured).
- Training can be **self-supervised**: maximise D_c(ŷ_c) (concave,
  subgradients available). Only parent data, A, b and c are needed, all
  stored, so no recollection.
  - The stored true gains supply the gap g − L̂ as an extra target or
    diagnostic.
- Upper side: the verified Set Cover repair gives Ĥ, so each child gets the
  interval [L̂, Ĥ] and the controller can use dominance.
- This is the "learned optimiser" view the literature motivates
  (DIPO-style dual learning, PDHG unrolling). It keeps the world-model
  semantics: the model imagines the child's optimal prices, i.e. its
  equilibrium state.
- Every prediction is mechanically checkable and never pruned on.

**Relation to the user's two responsibilities:**
- *Direction construction*: Proposition 1 says the ideal displacement is
  y*_c − y, so predicting ŷ_c − y is exactly direction construction with
  the step length included.
- *Propagation*: concavity means intermediate states need not be valid.
  Only the final ŷ_c is evaluated, and any ŷ_c ≥ 0 yields a valid bound.
  This answers the last question in the user's table: the transition may
  pass through invalid states; validity is checked once, at the end.

**Risks:**
- Learned duals may give loose bounds (L̂ ≪ g); 4A shows the easy rays give
  about 0.3% of g.
- The useful part of y*_c − y may be spread globally, not just near the
  candidate.
- The O(nnz) evaluation must be measured in the solver.
- Ranking may still be limited by bound looseness rather than by
  prediction.

## 7. Proposed next checks (need approval; saved data only; no training in the first)

1. **|Z \ F| count and slope decomposition** (minutes). Tests hypothesis
   §4.2. If degenerate at-bound columns account for most of the negative
   slopes, the direction construction must include them.
2. **Oracle ceiling for learned duals** (no training; needs child duals,
   which were not stored, so a small resolve of saved parents, about 15 ms
   per child).
   - Evaluate D_c along y + α(y*_c − y) restricted to the candidate's
     k-hop neighbourhood (k = 1, 2, global).
   - This shows how local a sufficient dual correction is, and whether a
     locally predicted ŷ_c could recover a meaningful share of g.
   - It is the go/no-go before any model is trained.

## 8. Correction (user review, 2026-12-31)

"Stops at the first blocking event" is too strong.
- A **dual price reaching zero** stops the ray, because continuing would
  break y ≥ 0.
- A **reduced cost reaching zero** only lowers the slope. Movement
  continues while the slope stays positive.
- Proposition 3's cap applies to the initial slope. The Stage 4A kink walk
  already followed rays through reduced-cost breakpoints up to the first
  non-positive slope or the price boundary.

## 9. Approved checks (saved data only; spec committed before execution)

No LP re-solves, training, collection or solver runs. Instances 1600–1644
only (1645–1649 untouched). Script: `tools/stage4a1_checks.py`.

**Check 1 — slope decomposition**
- Parents: the Stage 4A set (2,000-parent training sample and all
  selection parents), exact and local directions, same numerics as 4A.
- s₀ = direct − slack − frac − deg_lo − deg_hi:
  - direct = (d − x_j)h_j;
  - slack = sᵀp;
  - frac = Σ w_i over Z ∩ free with 1e-6 < x_i < 1 − 1e-6;
  - deg_lo = Σ h_i⁻ over Z ∩ free with x_i ≤ 1e-6;
  - deg_hi = Σ h_i⁺ over Z ∩ free with x_i ≥ 1 − 1e-6.
  - Fixed variables are excluded; they have no movement.
- Identity check against `child_eval`'s s₀.
- Reported:
  - counts of |Z ∩ frac|, |Z ∩ deg_lo| and |Z ∩ deg_hi| per parent;
  - the mean of each term;
  - the share of cases where s₀ ≤ 0 but s₀ + term > 0, removing each
    penalty group alone;
  - by side and trajectory.

**Check 2 — recovered child duals**
- Match within each instance: a later recorded node with depth + 1 and
  bounds equal to the parent's plus {x_choice = d}.
- Objective check: |v_child − v_parent − kid_graw[choice, d]| ≤ 1e-5.
- Reported: coverage (matched / 2 × parents) and its selection bias.
  Only the chosen branch's children that were processed and recorded
  (depth > 3, ≥ 2 fractional) can match.
- Per matched pair, Δy = y_c − y_p (both float64; ≤ 1e-9 snapped to 0):
  - **sparsity:** the fraction of rows with |Δy| > 1e-6;
  - **concentration:** the share of ‖Δy‖₁ in the top 5, 10 and 20 rows;
  - **locality:** the share of ‖Δy‖₁ and of changed rows on rows incident
    to j, on rows sharing a column with them (2-hop), and on the rest;
  - **active-set transitions:** priced → 0 and 0 → priced;
  - **gain recovery** (y′ = y_p with the rows in S copied from y_c;
    always ≥ 0):
    - R(S) = max(0, D_c(y′) − v_p) / g;
    - S = top-k by |Δy| (k = 5, 10, 20, 50), incident rows, 2-hop rows;
    - each against matched random subsets of the same size (5 draws);
    - sanity: R(all) ≈ 1.
  - Split by side and trajectory.
- Copying coordinates from an optimal child dual is a diagnostic. It is
  **not** an upper bound on locally optimised corrections.
- If coverage is too low, this is reported before any solves are proposed.

## 10. Results of the approved checks (2026-12-31; exploratory)

Scripts: `tools/stage4a1_checks.py` → `results/stage4/stage4a1_raw.json`
(85 MB, not committed; regenerable in about 3 min) and
`tools/stage4a1_report.py` → `results/stage4/stage4a1_report.txt`.

**Check 1 — slope decomposition** (11,925 parents; identity error ≤ 2.3e-7):
- **The degeneracy hypothesis (§4.2) is refuted.**
  - Zero-reduced-cost free columns at a bound: median 0 per parent (mean
    0.15 at the lower bound; any on 13.9% of parents; upper bound ≈ 0).
  - Their penalty averages about 0.01 and restores a positive slope in
    ≤ 0.6% of cases.
- The slack penalty is about 0: the priced rows are tight.
- **The whole obstacle is the fractional-column penalty.**

  | Direction | Side | Direct | Fractional penalty | s₀ ≤ 0 | Removing the fractional penalty restores s₀ > 0 |
  |---|---|---|---|---|---|
  | exact | up | 0.644 | 0.897 | 86.6% | 100% |
  | exact | down | 0.356 | 0.989 | 99.9% | 99.3% |
  | local | up | 0.644 | 0.644 (exactly equal) | 85.2% | 100% |
  | local | down | 0.356 | 4.398 | 100% | 99.8% |

  - The local up direction's penalty equals its direct benefit exactly, so
    its slope is structurally zero.
  - The same pattern holds for both trajectories.
- About 141 fractional columns face about 141 priced rows. The optimal face
  is essentially a square, nondegenerate fractional system: any price move
  that helps j's reduced cost is charged in full through the fractional
  siblings.
- The asymmetric weighting (§4.1) is the operative geometry, not
  degeneracy.

**Check 2 — recovered child duals:**
- Matched 88,609 of 178,650 sought children (49.6%; about one child per
  chosen branch; up and down equal). Objective check: 0 mismatches.
- Sanity: D_c(y_child) recovers the gain (median 0.999998).
- Selection bias: chosen-branch, processed children only.
- Price redistribution (all pairs; up/down and A-3/SB3 differ little):

  | Property | Value |
  |---|---|
  | Rows whose price changes | 32% (median 160 of 500; parent has about 141 priced) |
  | Active-set changes per pair | 22 priced → 0, 19 zero → priced |
  | Share of ‖Δy‖₁ in top 5 / 10 / 20 rows | 0.13 / 0.21 / 0.35 |
  | Incident rows (about 29) | 13.8% of mass (2.4× their row share); the rest sits in 2-hop rows (= all other rows on this generator) |

- **Partial corrections recover nothing:**
  - copying y_child on the top 5, 10, 20 or 50 rows by |Δy|, or on the
    incident rows, gives R = 0.000 in every group;
  - no pair gets more than 1%; random subsets also give 0;
  - only the full set (incident + 2-hop = all rows here) gives 1.0.
  - Mixing coordinates of two optimal duals breaks reduced-cost balance on
    the fractional columns. This matches Check 1. Not an upper bound on
    optimised local corrections, as specified.

**Answer to the compressibility question (on this evidence):**
- The optimal child dual response is **not compressible coordinate-wise**.
  About 160 coordinated price changes and about 40 active-set changes per
  child, and no subset of up to 50 rows recovers any of the gain.
- Direct dual prediction would therefore have to reproduce most of about
  160 coupled coordinates precisely enough to keep the fractional face
  balanced. Under the budget it is **substantially less attractive**.
- Not tested:
  - k between 50 and about 160;
  - optimised rather than copied local corrections;
  - low-rank (non-coordinate) structure in Δy.

  These are the remaining questions before ruling it out.
