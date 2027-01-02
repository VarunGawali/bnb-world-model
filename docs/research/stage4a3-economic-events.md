# Stage 4A.3 — action-conditioned prediction of economically significant LP events (theory; draft diagnostic, not run)

1 January 2027. Follows the Stage 4A.2 closure. Nothing has been trained,
solved or run.

## 1. Entity-level targets from the exact decomposition

For a child side (j, d) with any optimal child primal x′ (child slack
s′ = Ax′ − b ≥ 0), parent dual y ≥ 0, r = c − Aᵀy and parent box [l, u]:

    g = Σ_i e_i + Σ_k f_k,     e_i = y_i s′_i ≥ 0,
                               f_k = r_k⁺ (x′_k − l_k) + r_k⁻ (u_k − x′_k) ≥ 0.

(This is branch-response-theory §3. Stage 3A verified the four-term sums to
1.6e-7 on 595,500 children.)

- **Row events:** e_i > 0 only on priced rows (y_i > 0) that become slack
  in the child. About 141 candidate rows.
- **Column events:** f_k > 0 only on columns with r_k ≠ 0 (nonbasic at the
  parent, about 860) that move off their preferred bound.
  - The fixed candidate j has r_j = 0, so it contributes nothing directly.
    Its effect appears through the rows it stops covering (e_i) and the
    columns that replace it (f_k).
- **Factorisation:** e_i = y_i · 1[s′_i > 0] · E[s′_i | s′_i > 0]. The
  weight y_i is exact parent information; only the physical movement is
  learned. The same holds for f_k with weight |r_k|.
- **Aggregation is linear.** An error on entity i shifts ĝ by exactly that
  entity's error. There is no inversion coupling entities (the Stage 4A.2
  failure mode).
- **Not unique:** if the child LP is primal degenerate, x′ is not unique.
  The per-entity split can change while the sum g cannot. Entity targets
  are therefore "one optimal child", and total-gain supervision must stay
  (as for G).
- **Certification:** the estimate is for branching only. It is never a
  bound and never pruned on.

## 2. How it differs from Stage 3G

- G predicted three aggregates per child:
  - own rows (within-node centred R² +0.72);
  - other rows (−0.20);
  - reduced-cost movement (−0.04).
- The entity model predicts the addends of exactly those aggregates, with
  exact economic weights supplied from the LP.
- **The honest caveat:** "other rows" and "R⁺ + R⁻" *are* sums of distant
  row and column events. Their unpredictability in 3B is a direct warning.
  Entity supervision adds resolution (which entities, how much). It does not
  add information: whether a distant row goes slack is still decided by the
  global reoptimisation, which the odd-cycle argument says needs
  candidate-specific global context.
- So the approach helps only if:
  - (i) the economically significant events are **few and identifiable**
    from parent information, and
  - (ii) their errors are **small or common across candidates**, so they
    cancel in ranking.

  Both are data questions.

## 3. Error propagation into product ranking

- Controller: L = log ĝ⁺ + log ĝ⁻, choosing argmax over candidates.
- Let the events captured on a side carry fraction φ of g, predicted with
  relative error ε. Then

      log ĝ = log g + log φ + log(1 + ε) + O(missed events).

- **Missing a common fraction cancels.** If φ is the same for all
  candidates, log φ is a shared offset, and Stage 3E showed shared offsets
  are harmless.
- **What hurts ranking is the between-candidate variation** of log φ and
  of ε on both sides. It must stay below the within-node spread of true
  L, whose centred s.d. is about 0.26 (2 × 0.13 in m units, Stage 3B).
- In practice the *differential* capture, Var_cand(log φ⁺ + log φ⁻),
  matters more than the absolute capture. The user's question — are the
  largest contributions also the ones that differ between candidates? —
  is this quantity.
- **Tolerance from the 3E/SB3 evidence:** exact SB3 gives +0.50 points;
  learned arms with centred L error of about 0.19 gave ≤ +0.05. A useful
  entity model must push the centred error well below that, roughly toward
  about 0.1. D4 quantifies this from stored data.

## 4. What the saved data identify — and what they do not

| Quantity | Chosen, processed child (matched, about 49.6% of branches) | Other candidates' children / unprocessed siblings |
|---|---|---|
| Full x′ (entity targets e_i, f_k) | **Yes**: the matched child's stored x is an optimal child primal | No |
| Aggregate components (own rows, other rows, R⁺, R⁻) | Yes | **Yes, for all 6 top-3 children** (`comp`) |
| Total gain | Yes | Yes |

- **Entity sparsity and concentration can be measured** (on selected
  children, with selection bias).
- **Cross-candidate differential structure can only be measured at the
  aggregate-component level.**
- Entity-level ranking cannot be validated offline without new solves.
  The component sums of entity predictions can be checked against all six
  stored aggregates, which is a partial validation.

## 5. Computational plausibility

- Scoring every candidate entity means about 141 rows + about 860
  nonbasic columns ≈ 1,000 entities per child, about 6,000 per node.
- A 16 → 32 → 1 per-entity MLP needs about 3.3M multiply-adds, roughly
  1–3 ms numpy. **Over the 0.5 ms budget.**
- Feasible only with a cheap fixed pre-filter keeping K entities per child
  (K = 64 gives 384 evaluations per node, about 0.2 ms, plus the filter).
- That works only if a cheap parent-information score recalls the
  significant entities. This is D3.

## 6. Draft minimal diagnostic (saved data only; NOT run; needs approval)

- Matched pairs as in 4A.2 (the same 4,000-pair sample) plus the stored
  aggregate `comp` for all top-3 children.
- 1645–1649 untouched. No fitting, solves or training.

**D1 — concentration of the gain** (matched children):
- the number of entities with e_i or f_k > 1e-6;
- k₈₀ and k₉₀, the smallest numbers of entities carrying 80% and 90% of g;
- the split of the top-k₉₀ between rows and columns, and between rows
  incident to j, 2-hop rows, and columns.
- **Stop if median k₉₀ > 64.** Then the events are not concentrated enough
  for a K = 64 filter.

**D2 — differential structure across candidates** (all top-3 children;
stored aggregates):
- the within-node centred variance of L explained by each aggregate (own
  rows, other rows, R⁺ + R⁻);
- the cross-candidate s.d. of the captured fraction if only own-row events
  were predicted (log φ_own).
- This answers, at aggregate level, whether the dominant contributions are
  also the ones that differ between candidates.
- **Stop if** the own-row share explains < 25% of the centred L variance.
  Then the candidate-relevant signal sits in the distant terms 3B could not
  predict, and entity resolution alone will not help.

**D3 — identifiability by a fixed cheap score** (matched children; no
fitting):
- score rows by y_i × incidence/overlap with j, and columns by
  1/(|r_k| + ε) × shared tight rows with j's rows;
- recall@K (K = 16, 32, 64) of the entities making up 80% of g;
- random-K control.
- **Stop if recall@64 < 0.5.**

**D4 — ranking tolerance** (all top-3 children; stored gains):
- perturb true directional gains with multiplicative log-normal noise of
  s.d. σ, independent per (candidate, side), σ ∈ {0.05, 0.1, 0.2, 0.3};
- report the recovered share of A-3 → SB3 product regret;
- separately, a shared-per-node σ component, to show cancellation.
- This turns "required accuracy" into a number.
- **Stop if** the needed σ for ≥ 50% recovery is below the level the 3B
  arms' own directional errors suggest is reachable (about 0.1). That is a
  judgement call, reported with its evidence.

**D5 — cost:** operation counts for filter + K-entity scoring + aggregation
at K = 16 / 32 / 64.

**Decision:**
- all of D1–D3 pass and D4 gives a reachable σ → propose a pre-registered
  entity-event model against matched G/C controls;
- any stop → close this direction and report which property failed.

## 7. Amended D1–D5 (user approval 2027-01-01; committed before execution)

Saved data only: no training, no LP solves. Script:
`tools/stage4a3_diag.py`.

**Issue found while specifying D2 (pre-existing, Stages 3B/3E).**
- In `tools/stage3_train.py`, G's component head is supervised on
  components **divided by their training s.d.**
  (`comp = d["comp"] / cs`, cs ≈ [0.46, 0.11, 0.12]).
- G's total-gain loss is applied to the **unscaled sum** of the same
  outputs (`gain = c.sum(-1)`).
- The two targets conflict unless cs = 1. G's three outputs were therefore
  never a faithful raw-unit decomposition of its own gain.
- This confounds the G-vs-D "decomposition" comparisons in 3B and 3E. Those
  verdicts stand as measured, but they do not test the decomposition as
  intended.
- For D2, G-rel's per-component predictions are taken as the controller's
  own split of ĝ (the raw outputs ĉ_c, with ĝ = Σ ĉ_c). A component oracle
  replaces ĉ_c by the true raw component.

**D1 — economic concentration** (the 4A.2 sample of 4,000 matched
chosen-branch children; x′ = the matched child's stored x):
- e_i = y_i s′_i and f_k = r_k⁺(x′_k − l_k) + r_k⁻(u_k − x′_k), with
  parent y, r and box.
- Check: Σ ≈ g.
- Families:
  - incident rows (A_ij = 1);
  - non-incident rows;
  - columns (reduced-cost movement);
  - all combined.
- For each family: the median and p90 of k₅₀, k₈₀, k₉₀ and k₉₅ (smallest
  number of entities carrying that share of the family total), and the
  family's share of g.
- **Gate:** median k₉₀ (all) ≤ 64. Global families are reported separately.

**D2 — component-replacement oracles** (selection 1640–1644; all top-3
children; stored raw components, with R⁺ and R⁻ combined so the rare fourth
term is included):
- Start from G-rel's predicted components (3 seeds) and replace:

  | Oracle | Replaced with truth |
  |---|---|
  | O1 | incident ("own") rows |
  | O2 | non-incident rows |
  | O3 | reduced-cost movement |
  | O4 | O2 + O3 |
  | O5 | all (sanity: 100%) |

- Controller: argmax of the exact floored product over A-3's top-3
  (unrestricted).
- Reported: recovery of A-3 → SB3 regret, per instance and the mean.
- **Reading:** if O4 adds little over G-rel, drop global-event modelling
  for this controller.

**D3 — gain-weighted recall** (the same 4,000 children):
- R_K = (gain of the selected entities) / (gain of the family).
- Scores (fixed, no fitting):
  - rows: weight alone y_i; proximity alone (incident = top, else the
    share of the row's columns that also cover a row of j); proposed
    y_i × (10·incident + proximity);
  - columns: weight alone 1/(|r_k| + 1e-3); proximity alone, the number of
    j's rows the column covers; proposed
    (shared rows with j) / (|r_k| + 1e-3).
  - random (5 draws) and the hindsight ceiling (top-K by true
    contribution).
- Combined selection: top K/2 rows + top K/2 columns.
- K = 16, 32, 64, by family and side.
- **Gate:** combined proposed R₆₄ ≥ 0.5, with the global families reported
  separately. The proposed filter must beat both the weight-only and the
  proximity-only controls before its design is credited.

**D4 — realistic and synthetic errors** (selection 1640–1644; all top-3
children):
- (a) Interpolate ĝ_α = (1 − α) ĝ_G-rel + α g_true per side, for
  α ∈ {0, .25, .5, .75, 1}, with 3 seeds.
- (b) Synthetic multiplicative log-normal errors on true gains,
  σ ∈ {0.05, 0.1, 0.2, 0.3}, with four structures:
  - node-shared;
  - side-shared across candidates;
  - candidate-shared across both sides;
  - independent per (candidate, side).
- (c) G-rel's own log-error variance split into node, candidate and side
  parts.
- Reported: recovery curves, and the α or σ needed for 35%, 50% and 70%
  offline recovery. The solver mapping is unverified.

**D5 — cost** (operation counts):
- entity selection + features + per-entity inference + aggregation, for
  K = 16, 32, 64 per child, six children;
- against the **0.5 ms incremental budget** (G-rel alone already measured
  0.58 ms).

**Revised decision table (user):**

| Finding | Decision |
|---|---|
| Events diffuse | drop sparse entity prediction |
| Concentrated but not found by cheap filters | look for an analytical screening rule before any training |
| O4 adds little | drop global-event modelling for this controller |
| Identifiable and global information materially helps | proceed to architecture design, with a matched direct predictor given the same entity information |
| Accuracy or cost prohibitive | close this route |

## 8. Results (2027-01-01; exploratory)

Scripts: `tools/stage4a3_diag.py` → `results/stage4/stage4a3_raw.json` and
`tools/stage4a3_report.py` → `results/stage4/stage4a3_report.txt`.
- D1 and D3 use the 4A.2 sample of 4,000 matched chosen children. The
  entity sums match g to within 5.4e-7.
- D2 and D4 use all top-3 children of selection instances 1640–1644.

**D1 — concentration: PASS.** The gain is concentrated, including the
global families.

| Family | Share of g (median) | k₅₀ / k₈₀ / k₉₀ / k₉₅ median (p90) |
|---|---|---|
| incident rows | 0.12 (up 0.70, down 0.00) | 2 / 3 / 4 / 4 (3 / 6 / 7 / 8) |
| non-incident rows | 0.30 (up 0.16, down 0.52) | 4 / 8 / 10 / 12 (5 / 11 / 14 / 17) |
| columns | 0.26 (up 0.13, down 0.48) | 3 / 6 / 9 / 10 (4 / 9 / 12 / 15) |
| all | 1.00 | 5 / 12 / **17** / 22 (7 / 17 / 24 / 29) |

- Up children are dominated by over-covered incident rows. Down children
  are entirely global: non-incident rows plus replacement columns.

**D3 — gain-weighted recall: the combined gate passes narrowly, the global
families do not.**
- Combined R₆₄: proposed 0.511, weight-only 0.247, proximity-only 0.444,
  random 0.169. Gate passed.
  - Driven by up children (0.726). Down children get 0.296.
  - Incident recall is trivially 1.0: about 29 rows ≤ K.
- **Non-incident rows: nothing cheap finds them.**
  - R₆₄: random 0.480, proximity 0.491, weight 0.052, proposed 0.055.
  - Highly priced rows almost never become slack, and 2-hop proximity
    equals random on this generator.
- **Columns: parent reduced cost finds them.** R₆₄ weight 0.858, proposed
  0.704.
- Global families averaged: proposed R₆₄ 0.380 < 0.5. On the global part
  the proposed score does **not** beat the weight-only control (0.455).

**D2 — component oracles** (recovery of A-3 → SB3 regret, mean of 3 G-rel
seeds):

| | G-rel | O1 incident | O2 non-incident | O3 columns | **O4 global (O2 + O3)** | O5 all |
|---|---|---|---|---|---|---|
| recovery | 15.8% | 26.5% | 49.7% | 54.5% | **74.3%** | 100% |

- Consistent on every instance (O4 72.7–76.9%).
- **Perfect global-component information would raise decision quality
  from 16% to 74%.** Incident rows alone add about 11 points.
- This confirms at decision level that the missing information is global.

**D4 — required accuracy:**
- Interpolation toward the truth, recovery by α: 0 → 15.8%, 0.25 → 63.1%,
  0.5 → 89.0%, 0.75 → 98.2%. Correcting a quarter of G-rel's error is
  worth about 47 points.
- Synthetic errors:
  - node-shared and side-shared errors cost nothing (100% at σ = 0.3);
  - candidate-shared σ for 70 / 50 / 35% recovery ≈ 0.12 / 0.18 / 0.24;
  - independent directional σ ≈ 0.17 / 0.26 / 0.34.
- G-rel's log-error variance: node 0.019, candidate 0.015, side 0.013,
  residual 0.016. The ranking-relevant s.d. ≈ 0.18.
  - Yet G-rel recovers only 16%, far less than random noise of that size
    (about 50–70%).
  - **Its errors are structured against the ranking**: predictions shrunk
    toward the node mean, consistent with the D4 interpolation jump.
  - Reducing the *magnitude* of error is not the issue. Its *correlation
    with the true candidate differences* is.

**D5 — cost (operation counts; not measured):**
- K = 32 (16 rows + 16 columns) × 6 children = 192 entity evaluations.
  - A 16 → 32 → 1 MLP needs about 0.1M multiply-adds.
  - Scores: column scores O(29·n) per candidate; row proximity O(nnz) per
    candidate.
- Estimated about 0.15–0.3 ms incremental, on top of the existing
  pipeline.
- G-rel already costs 0.58 ms, so the entity route fits 0.5 ms **only if it
  replaces G's head and shares the feature pass**. Not established.

**Decision (user's table):**
- Events concentrated: yes (D1).
- Global information materially improves ranking: yes (D2, O4 = 74%).
- **Binding row: concentrated but cheap filters cannot locate them.** This
  holds for the non-incident rows, the largest global family for down
  children, where no cheap score beats random.
- → **Look for an analytical screening rule for rows that become slack
  before any training.**
- Columns are already screened well by parent reduced cost.
- Also noted: the G component-loss scaling issue (§7). Any future
  structured model must supervise components in raw units.
