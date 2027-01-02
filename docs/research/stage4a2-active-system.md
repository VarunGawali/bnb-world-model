# Stage 4A.2 — active-system geometry and structured response compression (theory; no runs)

1 January 2027. Follows the Stage 4A.1 checks
(`stage4a1-reformulation.md` §10). Direct dual prediction and Stage 4B are
on hold. This note separates what theory settles from what needs saved
data, and proposes no parameter sweeps and no collection.

Notation:
- Parent in equality form with row surpluses.
- Optimal basis B of size m = 500.
- P: positively priced rows. F: fractional columns. T: tight rows whose
  surplus is nonbasic (P ⊆ T).
- x is the parent primal; Δy = y_c − y_p for a child c.

## 1. When is M = A[P, F] square and nonsingular? (theory)

In a vertex solution every fractional column is basic. Basic slots are
filled by F, the surpluses of non-tight rows, and possibly primal-degenerate
basic structurals or tight-row surpluses. So

    m = |F| + |basic surpluses| + |degenerate basic others|,

and the nonbasic surpluses T satisfy |T| = |F| + |degenerate basic others|.

- **Proposition 1.** If the basis is F ∪ {surpluses of rows ∉ T} (no
  degenerate basic structurals), then after permutation B = [A_{:,F}  −I_{·,∉T}],
  so |det B| = |det A[T, F]| ≠ 0. **A[T, F] is square and nonsingular
  automatically**, because B is a basis.
- If in addition y_i > 0 on every row of T (no dual degeneracy on rows),
  then T = P and M = A[P, F] is that matrix.
- Otherwise |P| < |T|. The correct square system is A[T, F], and the rows
  in T \ P carry the sign constraint p_i ≥ 0.
- The smoke parents (135/135, 161/161, 122/121) suggest the square case
  dominates. The *frequency* and the *conditioning* are data questions
  (§6, Q1).

## 2. The unregularised direction is the Stage 2A tableau estimate (theory)

- **Proposition 2.** In the Proposition 1 case, p_j = A[T, F]^{−T} e_j
  equals the row of B⁻¹ for basic x_j, restricted to T (it is zero on rows
  with basic surpluses). So h_F = −e_j: every sibling fractional reduced
  cost is unchanged.
- With Check 1's decomposition:
  - slack penalty = 0 (p lives on tight rows);
  - fractional penalty = 0;
  - degenerate-bound penalty ≈ 0 (Check 1);
  - so **s₀ = x_j (down) and 1 − x_j (up), always positive.**
- This confirms the user's hypothesis as far as the *slope* goes.
  Regularisation (λ = 0.1) destroyed an exact cancellation.
- **Proposition 3.** Along y_p + α p_j, D_c is the dual of the one-row
  fractional knapsack over nonbasic movements priced by reduced cost.
  - Each binary column contributes a reduced-cost breakpoint with finite
    capacity (a *bound flip*: the slope drops, movement continues).
  - Each surplus contributes a breakpoint with infinite capacity (a priced
    row's y reaches 0: the ray must stop, a true pivot).
  - The kink walk to the first non-positive slope is therefore the
    **long-step (bound-flipping) dual ratio test**: the first iteration of
    dual simplex on the child. Its value is the Driebeek–Tomlin penalty
    with bound flipping.
  - That is exactly `NeuralBnBSolver._tableau_gains`
    (`bnb_wm/solver/neural_bnb.py`, one-row knapsack over nonbasic
    movements).
- **It has already been measured (Stage 2A, 2026-12-30):**
  - always a valid lower estimate (768/768);
  - median ≈ e^{4.77} ≈ **120× smaller than the true gain**;
  - ranks like SB3 on only 42% of nodes;
  - captures −4.9% of A-3's top-3 regret;
  - 15 ms for the top-3 with a dense LU.
- **Consequence:**
  - With λ = 0.1 the ray fails at the slope.
  - With λ → 0 it has the right slope but stops after about 1/120 of the
    gain, at the first non-flippable breakpoint.
  - The obstacle is **finite movement**: the child needs a pivot sequence,
    not a better first direction. No new direction experiment is needed.
    Both ends are already measured.
- Conditioning matters for speed and stability, not for this conclusion.

## 3. Three kinds of compression, settled or bounded by theory

**(a) Coordinate sparsity — settled (no).** Check 2: about 160 rows change;
copying up to 50 of them recovers 0%.

**(b) Algorithmic compression — exists, but it is long.**
- In dual simplex each iteration t moves y along a row ρ_t of the current
  B_t⁻¹ by a step α_t, and B_{t+1} = B_t + rank-one update
  (Sherman–Morrison / product form). So

      Δy = Σ_{t=1}^{K} α_t ρ_t.

- The Stage 3A probes, warm-started from the parent basis, averaged
  **K ≈ 99 iterations per child** (14.5 ms).
- The compact generator is dual simplex itself, about 99 sequential
  pivots, each with a combinatorial ratio test (an argmin over
  breakpoints).
- Span dimension ≤ K ≈ 99 against about 160 rows. That is not low rank in
  any useful sense.

**(c) Operator-coordinate sparsity — a real structure (new here).**
- **Proposition 4.** For a feasible, finite child with optimal (x_c, y_c),
  every column fractional in both parent and child has zero reduced cost in
  both, so

      A_{:, F ∩ F_c}ᵀ Δy = 0      (and Δr_i = 0 for i ∈ F ∩ F_c).

- Δy lives on rows P ∪ P_c (about 141 + 19 ≈ 160) and must satisfy
  |F ∩ F_c| homogeneous equations (about 115; Stage 3A turnover).
- **Its intrinsic dimension is at most |P ∪ P_c| − rank(A[P ∪ P_c, F ∩ F_c]),
  roughly 40–50.** That is the size of the *active-set change*: columns
  leaving or entering F and rows leaving or entering P (Check 2: 22 + 19
  row changes).
- Equivalently, in reduced-cost coordinates Δr_F = −A[·, F]ᵀ Δy is
  **supported only on F \ F_c** (columns that leave the fractional set),
  about 15–25 entries, although Δy is dense in row coordinates.
- **Dense price movement is generated by a sparse structural change.**
  This is the compact mechanism the user anticipated. It is the operator
  view: Δy = (coupling operator)⁻ᵀ × (sparse structural disturbance).

**Proposition 5 (exact reconstruction from the active set).**
- Given the child's active structure (P_c, F_c) and its fixed-at-bound
  columns, y_c solves the square system A[P_c, F_c]ᵀ y = c_{F_c} (or a
  least-squares system if there is degeneracy).
- So **y_c is a deterministic function of a discrete object**, the child
  active set, plus one linear solve.
- The rows changing (about 40) and the columns changing (about 35) are the
  only learned content. The linear algebra is exact.

## 4. Candidate architecture this suggests (not yet justified)

**Imagine the successor's active structure; compute its prices exactly.**
1. For each candidate side, a model predicts the child's active-set
   *change*: rows entering/leaving P and columns entering/leaving F,
   conditioned on (j, d) and the parent state. This is the world-model
   content: a discrete transition of the optimisation structure.
2. Exact mechanics: solve A[P̂_c, F̂_c]ᵀ y = c_{F̂_c} by a rank-k update of
   the parent factorisation, with k about 40 (Woodbury: O(|P|k + k³)
   after factor reuse), then project ŷ ≥ 0.
3. D_c(ŷ) − v_p is a **valid lower bound** for any prediction (weak
   duality). The Set Cover repair gives the upper end.

Why it could beat direct SB prediction:
- the target is structural and checkable;
- balance on the surviving fractional face is enforced exactly (the
  failure mode of Check 2's copying);
- errors degrade a certified bound instead of producing an arbitrary
  score.

Why it may fail:
- about 40 row changes plus about 35 column changes is a large
  combinatorial target;
- one wrong entering row can unbalance the system, in the same way copying
  did;
- the solve plus projection costs about 0.1–0.3 ms per child dense, so six
  per node is over budget without factor reuse (unmeasured).

It stays a hypothesis until §6 Q3 shows how many active-set errors the
bound tolerates.

## 5. What theory settles vs what needs saved data

| Question | Settled by theory? | Status |
|---|---|---|
| When is M square and nonsingular? | Yes (Prop. 1: whenever the basis is F ∪ surpluses; T = P without row dual degeneracy) | frequency and conditioning need data (Q1) |
| Does regularisation explain the 4A slope failure? | Yes (Prop. 2: λ → 0 gives s₀ = x_j or 1 − x_j > 0) | — |
| Does removing interference give meaningful finite movement? | Yes, **no** (Prop. 3 = Stage 2A penalty, already measured at about 1/120 of the gain) | no new run |
| Transition complexity | Bounded: K ≈ 99 dual pivots per child (logged) | per-child counts not stored |
| Coordinate / low-rank compression | Coordinate: settled no. Span of K ≈ 99 pivots: not low rank | — |
| Operator-coordinate compression | Prop. 4: dimension ≲ active-set change (about 40–50) | size and dual-bound value need data (Q2, Q3) |

## 6. Proposed saved-data checks (need approval; 1600–1644 matched pairs from Stage 4A.1; no solves of new LPs, no training, no sweeps)

- **Q1 — active-system shape.**
  - Per parent: |P|, |T| (tight rows), |F|, rank and condition number of
    A[T, F].
  - The share of parents in the Proposition 1 case.
  - Minutes of CPU.
- **Q2 — operator-coordinate sparsity.**
  - Per matched pair: verify A_{:, F ∩ F_c}ᵀ Δy ≈ 0.
  - Report the share of ‖Δr_F‖₁ on F \ F_c, the number of nonzeros of
    Δr_F, and the observed active-set change sizes (rows ± and columns ±).
  - F_c comes from the matched child's stored x.
- **Q3 — how accurate must an active-set prediction be?**
  - Reconstruct y_c from the true (P_c, F_c) by the Proposition 5 solve.
    Sanity: dual-bound recovery ≈ 1.
  - Then corrupt k of the true changes (k = 1, 2, 5, 10; random
    entering/leaving flips; 5 draws each), re-solve, project ŷ ≥ 0, and
    report the dual-bound recovery R(k).
  - Also report the "parent structure only" baseline (k = all changes
    missed).
  - Dual-bound recovery is the measure (not variance explained), per the
    user's caution.
  - **Go/no-go:** if R(1) or R(2) already collapses near 0, the
    active-set route is as brittle as coordinate copying and should be
    dropped. If R stays high for a few errors, §4 becomes a candidate for a
    pre-registered design.
- Cost: matched pairs only; one dense |P| ≈ 160 solve per reconstruction
  (sub-ms). Instance-level reporting. No pooling of row identities across
  instances.

## 7. Qualifications and refined Q1–Q3 (user approval 2027-01-01; committed before execution)

**Qualifications:**
- **Effective dimension.** The intrinsic dimension is
  dim ker(A_{U,F_s}ᵀ) = |U| − rank(A_{U,F_s}), with U = P_p ∪ P_c and
  F_s = F_p ∩ F_c. It is **computed** here, not assumed (the 40–50 was an
  estimate).
  - A pivot count (about 99) says nothing about the low-rank
    approximability of the response.
- **Reconstruction safeguards.** A predicted (P′, F′) can give:
  - a singular or rectangular system;
  - negative prices;
  - wrong reduced-cost signs;
  - an unstable solve.

  A valid lower bound needs ŷ ≥ 0 and the full box dual D_c(ŷ). Clipping
  negatives can destroy the fractional balance that reconstruction is meant
  to preserve. §4's "any prediction yields a valid bound" holds only after
  ŷ ← max(ŷ, 0), with the bound evaluated in full.

**Data:**
- Matched recorded parent → child pairs (Stage 4A.1 matching, 1600–1644).
- Fixed sample: 4,000 pairs, 1,000 per (side × trajectory), seeded.
- No new LP solves, training, sweeps or solver runs.
- Script: `tools/stage4a2_checks.py`.

**Definitions** (float64; stored float32 states; same snapping as 4A):
- T: tight rows, |Ax − b| ≤ 1e-6.
- P: priced rows, y > 1e-6.
- F: free columns with 1e-6 < x < 1 − 1e-6.
- Numerical rank: singular values > 1e-10 σ_max.
- Condition number: σ_max / σ_min.

**Q1 — geometry**, for parent and child:
- |T|, |P| and |F|;
- how often |T| = |F| and |P| = |F|;
- rank deficiency and the condition-number distribution of A[T, F] and
  A[P, F].

**Q2 — structural compression:**
- columns retained (F_s), entering and leaving; rows retained, entering
  and leaving;
- the balance residual ‖A_{:,F_s}ᵀ Δy‖∞;
- the actual null-space dimension |U| − rank(A[U, F_s]);
- Δr = −AᵀΔy: the share of ‖Δr_{F_p}‖₁ on F_p \ F_c (leaving) vs F_s,
  and the share of ‖Δr‖₁ over all columns that falls inside F_p.

**Q3 — error sensitivity (decisive):**
- Reconstruction from (P′, F′):
  - solve A[P′, F′]ᵀ y_{P′} = c_{F′} (square: direct solve; otherwise
    least squares); y = 0 off P′; ŷ = max(y, 0);
  - recovery R = max(0, D_c(ŷ) − v_p) / g.
  - Failure (rank-deficient or condition > 1e12, or non-finite) falls
    back to the parent dual, i.e. R = 0.
- Reported:
  - success rate;
  - negative-price frequency before repair;
  - singular frequency;
  - post-repair fractional-balance residual max_{i∈F′} |r_i(ŷ)|;
  - median, lower quartile and mean of R, with failures included as 0.
- k = 0 is the true (P_c, F_c), the sanity check.
- Error types (k ∈ {1, 2, 5, 10}, 5 draws each):
  1. **Row swaps** (cardinality-preserving): k rows of P_c replaced by k
     from the pool (P_p ∪ T_c) \ P_c, or other rows if the pool is short.
  2. **Column swaps** (cardinality-preserving): k columns of F_c replaced
     by k from F_p \ F_c, or other free columns.
  3. **Combined** (cardinality-preserving): each of the k errors is a row
     or column swap with probability 1/2.
  4. **Missed transitions** (secondary; changes cardinality): k elements of
     the true changes (P_p Δ P_c) ∪ (F_p Δ F_c) reverted to parent status,
     plus "all missed" = parent structure.
- Split by side and trajectory. Sibling-product recovery
  R(up) × R(down) × g-weighting is reported where both children of a
  parent are matched (coverage reported).
- Caveat: selected, processed branches only. This does **not** establish
  counterfactual ranking accuracy across candidates.

## 8. Results of Q1–Q3 (2027-01-01; exploratory)

Scripts: `tools/stage4a2_checks.py` → `results/stage4/stage4a2_raw.json`
(31 MB, not committed; regenerable in about 8 min) and
`tools/stage4a2_report.py` → `results/stage4/stage4a2_report.txt` /
`stage4a2_summary.json`.

Sample: 4,000 matched pairs, 1,000 per side × trajectory, from 88,609
available.

**Q1 — geometry:** well-conditioned, usually square, never rank-deficient.

| System | Square | Full rank | cond (square) median / p90 / max |
|---|---|---|---|
| parent A[P, F] | 88.2% | 100% | 231 / 465 / 9,114 |
| parent A[T, F] | 70.9% | 100% | 232 / 463 / 9,114 |
| child A[P, F] | 84.0% | 100% | 230 / 452 / 2,851 |
| child A[T, F] | 64.3% | 100% | 237 / 465 / 2,851 |

- Medians |T|, |P|, |F| = 142 / 141 / 141 (parent) and 139 / 138 / 138
  (child).
- |P| < |T| (row dual degeneracy) in 21% of parents and 24% of children.

**Q2 — structural compression:** the operator view is confirmed.
- Columns: 123 retained, 15 entering, 18 leaving (medians).
- Priced rows: 119 retained, 19 entering, 21 leaving.
- Balance ‖A_{:,F_s}ᵀΔy‖∞: median 1.2e-7 (float32 level). Proposition 4
  holds.
- **Null-space dimension: median 37 (IQR 31–42)** out of |U| ≈ 160, in line
  with the 40–50 estimate.
- On parent-fractional columns, Δr sits **entirely on leaving columns**
  (median share 1.000; about 18 nonzeros).
- But those are only **2.6%** of the all-column ‖Δr‖₁. Most reduced-cost
  change is on nonbasic columns outside F_p. It is sparse in
  F-coordinates, not in general.

**Q3 — error sensitivity:** hard reconstruction is brittle. Failures count
as 0.

| Case | Reconstructs | Negative prices before repair | Mean R | R > 50% |
|---|---|---|---|---|
| true active set (k = 0) | 84.0% | 0% | 0.840 (R = 1.000 when it reconstructs) | 84.0% |
| 1 row swap | 82.7% | 99.3% | 0.031 | 3.4% |
| 1 column swap | 82.1% | 95.3% | 0.100 | 10.8% |
| 1 combined error | 82.3% | 97.4% | 0.065 | 6.9% |
| 1 missed transition | 42.6% | 85.5% | 0.124 | 13.4% |
| 2 errors (row / col / comb / missed) | — | ≥ 96% | 0.001 / 0.017 / 0.007 / 0.079 | ≤ 8.5% |
| ≥ 5 errors, any type | — | ≈ 100% | ≈ 0.000 | ≈ 0% |

- Median and lower-quartile R are 0.000 for every error case.
- After clipping, the fractional-balance residual is 0.3–12 (against 6e-15
  for the true set). Clipping destroys the balance, as anticipated.
- **The true active set fails in 16% of pairs (25% of up children).** The
  spec's failure rule treats systems with more priced rows than fractional
  columns as failures. Those cases need the tight/zero-priced rows and
  degenerate basic columns from the full basis, so P and F alone are not a
  complete state description.
- Column errors are somewhat less destructive than row errors (1 error:
  0.100 vs 0.031 mean R); both collapse by k = 2.
- Side and trajectory give the same picture.
- Sibling product (92 parents with both children sampled): k = 0 mean 0.64
  (reconstruction failures); any single error gives about 0.00–0.01.

**Decision (user's table):**
- "One or two errors destroy nearly all recovery" → **drop hard active-set
  reconstruction.**
- Secondary: "true active sets frequently fail reconstruction" (16%) means
  the representation needs the full basis (T, degenerate columns), not just
  (P, F).
- Still open (user): continuous or probabilistic active-set
  representations. The structure they would exploit is real (null dimension
  about 37, Δr supported on leaving columns). The exactness the hard route
  relies on is what breaks.

## 9. Closure (2027-01-01, user decision)

Hard active-set reconstruction is **closed** as a failed screen. Stage 4B
stays on hold. The structural insight is kept:
- null-space dimension about 37;
- on parent-fractional columns, Δr is supported on leaving columns only.

Next: `stage4a3-economic-events.md` (theory and draft diagnostic; not run).
