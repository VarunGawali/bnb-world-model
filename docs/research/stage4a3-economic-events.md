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
