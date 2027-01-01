# Stage 5 — asymmetric economic transition model: architecture, data feasibility, runtime, pre-registration (DRAFT for review; nothing trained)

1 January 2027. This is the final world-model architecture investigation
(user decision). The inference budget is a **deployment criterion**, not a
prerequisite for testing scientific impact. The solver-quality gates are
unchanged.

## 1. Architecture

**Shared inputs per candidate j**, computed once per parent, as in G-rel2
and C-rel:
- A-3's 277 inputs X_j, reused from A-3's own call;
- 18 StructCache features;
- for the down child only, the analytical **replacement pressure**
  (final sprint S2, variant b):

      d = [x_j a_j − s]₊
      q_k = (Aᵀd)_k (u_k − x_k) / (0.01 + r_k⁺)   (k ≠ j; nonbasic and fractional)
      p = A q

**Arm EW — economic world model (the proposed model).**
- **Candidate transition (shared with G-rel2):**
  - s_j = ReLU(W_e [X_j, shared]);
  - s′_{j,d} = LN(s_j + T₂ ReLU(T₁[s_j, e_d] + T_φ φ_d)).
  - This is the action-conditioned latent state of the imagined child.
- **Up child (aggregate):**
  - the decoder on s′_{j,up} gives three nonnegative components in **raw
    gain units** (own rows, other rows, R⁺ + R⁻), as in G-rel2;
  - ĝ_up = Σ components.
- **Down child (entity-level economic transition):**
  - *Row entities:* all positively priced rows i ∈ P (about 141).
    - Features: y_i, s_i, row degree, incident_ij, p_i, d_i, x_j, plus an
      8-dim projection of s′_{j,down} (the imagined state conditions every
      entity).
    - Head: MLP 16 → 32 → 1 with softplus, giving the predicted child slack
      ŝ′_i; ê_i = y_i ŝ′_i (exact parent price weight).
  - *Column entities:* the top 48 columns by q_k.
    - Features: r_k, x_k, q_k, (Aᵀd)_k, u_k − x_k, |a_k ∩ a_j|, x_j, plus
      the 8-dim state projection.
    - Head: MLP 16 → 32 → 1 with sigmoid × (u_k − x_k), giving the predicted
      movement m̂_k; f̂_k = |r_k| m̂_k (exact reduced-cost weight).
  - *Remainder:* a softplus scalar from s′_{j,down} for contributions
    outside the 48 selected columns. S2 shows about 14% of column gain
    falls outside a K = 64 reduced-cost filter.
  - ĝ_down = Σ_{i∈P} ê_i + Σ_k f̂_k + remainder.
- **Controller:** the exact floored product over A-3's top-3, then
  selective override with τ chosen on the selection set (as in Stage 3E).

**Arm DP — matched direct predictor (identical information, no transition
and no economic aggregation).**
- The same per-entity feature vectors, **without** the s′ projection,
  passed through the same per-entity MLP trunk (16 → 32).
- Pooled by a y/|r|-weighted sum and by a mean (Deep Sets).
- Concatenated with [X_j, shared] and fed to a C-rel-style head predicting
  (m, a) per candidate, i.e. directional log-gains directly.
- Parameter count matched to EW within ±10%.
- It sees every number EW sees. It lacks:
  - (i) the action-conditioned latent transition;
  - (ii) the structured per-entity physical prediction weighted by exact LP
    prices.

**Arm EW-agg — selection-bias ablation.** EW trained **without**
entity-level labels, with aggregate supervision only (§2).

**Reference arms (no retraining):** A-3, C-rel, G-rel2.

## 2. Training data and selection bias

**Available (saved data, no new solves):**

| Label | Scope | Count (training 1600–1639) | Selection |
|---|---|---|---|
| total gain g, all 6 children | every parent, all top-3 candidates | 79,400 parents × 6 | **unbiased** (all probed children) |
| aggregate components (own rows, other rows, R⁺ + R⁻), all 6 children | same | same | **unbiased** |
| entity labels e_i, f_k (from the matched child's stored x′) | matched **chosen**, **processed** down children | **39,380** of 238,200 down children (16.5%) | **biased** |

**Measured bias** (`results/stage4/stage5_label_bias.txt`):
- Matched children are **all chosen candidates** (72% are A-3's top-1,
  against 33% of all down children).
- They are **early in the search**: 20% come from the second half of
  recorded nodes, against 50%. Later children were often not processed
  before the node limit.
- Gains are similar (median 0.323 vs 0.314 for all down children), and so
  are component shares (other rows 0.52 / columns 0.48 in every subset).

**Handling:**
1. **The primary supervision is unbiased.** EW's down-side entity
   predictions are trained through their **sums**:
   - Σ_{i non-incident} ê_i ↔ stored "other rows";
   - Σ_{i incident} ê_i ↔ stored "own rows";
   - Σ f̂ + remainder ↔ stored R⁺ + R⁻.

   The total ĝ_down ↔ g, for all six children of every parent. The relative
   (centred log-product) loss is applied over all candidates, as in 3E.
2. **Entity labels are auxiliary only** (weight λ_ent = 0.3, fixed): a
   per-entity Huber loss on ŝ′_i and m̂_k for matched children only. EW-agg
   removes this term. EW vs EW-agg measures what the biased labels add.
3. **All claims are evaluated on unbiased targets:**
   - aggregate components and gains for all children;
   - solver runs on fresh instances.
   - Entity-level metrics are reported as "matched, chosen, early-search
     children only".
4. As a check, the covariate shift is reported (candidate rank, search
   position) for the entity-loss subset against all children.

**Feature extraction:**
- Recomputed on the fly from stored parent states (par_x, par_y, par_rc,
  par_bits) and A.
- About 0.5–1 ms per parent for six children (S3: roughly 0.9 ms
  in-solver), so about 1–2 min per epoch on 4 CPUs.
- The entity feature tensor is not stored (it would be about 1.3 GB).

## 3. Expected runtime

**Training (cloud CPU, estimates):**
- 79,400 parents × about 570 entities (3 × [141 + 48]) per epoch, plus 3
  up-child aggregates.
- 32-wide entity MLPs: about 2–4 min per epoch per run including feature
  extraction.
- At most 20 epochs with patience 4. Earlier arms peaked in epochs 0–3, so
  expect about 5–10 epochs.
- 3 arms × 3 seeds = 9 runs at about 20–40 min each on 4 workers: **about
  1–1.5 h**.

**Inference (deployment criterion)** — S3 in-solver measurement, untrained,
same shapes:
- entity pipeline without up pressure: 0.89–0.96 ms;
- plus StructCache: 0.13 ms;
- plus the up aggregate head: about 0.19 ms.
- **EW ≈ 1.1–1.3 ms** per deep node. **DP ≈ 1.0–1.2 ms** (same features,
  pooling head).
- Both exceed the 0.5 ms target, and it is charged in full in the
  equal-wall-time claim.

**Solver confirmation:**
- 8 fresh instances × {A-3, EW + τ, DP + τ, C2SB3} × 2,000 nodes: about
  1 h.
- Equal-wall-time (300 s) only if claim 2 passes: about 1.5 h.

## 4. Pre-registration (draft; frozen after review, before training)

- **Splits:** train 1600–1639; selection 1640–1644 (early stopping, τ);
  offline report 1645–1649. The report set has been inspected before, so it
  is labelled **exploratory**.
- **Solver confirmation:** fresh seeds **750500–750507** (unused).
- **Fixed settings (no hyper-parameter search):**
  - 3 seeds per arm;
  - λ_ent = 0.3, component β = 0.3, state projection 8, entity MLP
    16 → 32 → 1;
  - K_col = 48, ε = 0.01;
  - Adam 1e-3, batch 128 parents, ≤ 20 epochs, patience 4;
  - early stopping on selection argmax regret.

**Claim 1 — transition prediction** (offline, all children, unbiased
targets; EW vs DP, 3-seed means per report instance). Both required:
- (a) **down-child** centred log-gain error: EW lower than DP by ≥ 5%, on
  ≥ 4/5 instances;
- (b) **down-child global-component error** (other rows, columns): EW
  lower than DP's matched linear probe of its pooled representation by
  ≥ 5%, on ≥ 4/5 instances.
- Reported, not gated: entity-level gain-weighted recall@32 of EW's ê
  against the pressure-only score. On matched children only (biased).

**Claim 2 — independent branching improvement.**
- *Offline* (report set, thresholded net, 3E §18.6 rules), all of:
  - EW net > 0;
  - EW − DP ≥ 0.10 × max(DP, 0);
  - EW > DP on ≥ 4/5 instances.
- *Solver* (fresh seeds, unchanged gates):
  - EW + τ vs A-3: Δ LB ≥ +0.35 at 1,000 nodes;
  - > 0 on ≥ 6/8 instances;
  - mean > 0 at matched ordinary LP work.
- **World-model attribution** additionally requires EW + τ > DP + τ at
  1,000 nodes on ≥ 6/8 instances.
- EW vs EW-agg is reported to show what the biased entity labels add.

**Claim 3 — equal-wall-time efficiency** (only if claim 2's solver gate
passes):
- 300 s equal wall time, inference included, against A-3 and A3dive on the
  same 8 fresh instances;
- LB, primal gap and primal integral as in the hard-tier protocol.
- 0.5 ms is the deployment target, with measured cost reported.

**Stop rules:**
- If claim 1 fails, no solver runs. The result is reported as "no
  transition-prediction advantage".
- If claim 2's offline part fails, no solver runs.
- The gates are not changed after training.

## 5. What is reused

- Stage 3A data: 50 instances, parent states, top-3 gains and components.
- Stage 4A.1/4A.2 matching code (entity labels).
- S2 pressure code and S3 vectorised feature code (shared between training
  and the deployed hook).
- Stage 3E controller, τ selection and analysis scripts.
- The Stage 3E/Step 2 solver integration (`s3e_` rerank hook) generalises
  to the new arms.

## 6. Final amendments (user approval 2027-01-01; committed before training)

**A. DP as a strong control.**
- DP receives exactly EW's inputs: [X_j, 18 structural features]; every
  down-child row entity (y_i, s_i, degree, incident, pressure p_i,
  deficit d_i, x_j); every column entity (r_k, x_k, q_k, (Aᵀd)_k,
  u_k − x_k, |r_k|, x_j).
  - Prices and reduced costs are included, and both get the same
    directional one-hot and φ_d.
- Architecture:
  - entity trunks 7 → 32 (ReLU), pooled by price-weighted sum, mean, and
    incident-masked sum (rows), and by |r|-weighted sum and mean
    (columns);
  - the pooled vector is concatenated with [X_j, S] and fed to an MLP
    (width 108) → (m, a);
  - **plus auxiliary heads** for the 3 components × 2 sides (softplus, raw
    gain units), trained with the same β = 0.3 s.d.-normalised loss as EW.
- DP is parameter-matched to EW within ±10% (exact counts reported).

**B. Transition ablation (diagnostic, after training, EW only).**
- EW is evaluated with its s′ states:
  - (i) as trained;
  - (ii) shuffled between the candidates of the same node (a fixed
    derangement);
  - (iii) replaced by the pre-transition parent state s_j (same 88 dims).
- Explicit entity features are unchanged.
- Reported: recovery and down-child centred error.
- Distribution shift under swapping is acknowledged.

**C. Aggregate identity.**
- ĝ↓ = Σ_{i∈P} y_i ŝ′_i + Σ_{k∈K48} |r_k| m̂_k + ĝ_rem. Every term is
  ≥ 0 and in raw gain units.
- ĝ_rem is supervised, on matched children, against the true residual
  (R⁺ + R⁻) − Σ_{k∈K48} f_k.
- Reported: the mean share of ĝ↓ coming from ĝ_rem. A share above 50%
  is flagged as the entity mechanism being bypassed.

**D. Held-out successor query.**
- Fractional-set turnover, with the §11 probe protocol (ridge α = 1,
  identical direction encoding, the same 20,000-parent fit sample).
  - EW representation: s′_{j,d}.
  - DP representation: the penultimate hidden layer of its head.
- Reported separately from gain accuracy as claim 1c: ≥ 5% MAE reduction
  and ≥ 4/5 instances.
- Required for any statement that EW's latent is a richer successor state;
  not required for claim 1's gain-prediction part.

**E. Frozen statistical definitions.**
- **Unit:** the instance (1645–1649 offline; 750500–750507 solver). Each
  metric is computed per instance per seed, averaged over the 3 seeds per
  instance, then compared across instances. "Mean" means the unweighted
  mean over instances.
- **Claim 1a metric:** RMSE of within-node centred log(ĝ↓ + 1e-3) minus
  within-node centred log(g↓ + 1e-3), over parents with all 3 candidates
  valid.
  - Pass: mean(EW) ≤ 0.95 × mean(DP) **and** EW < DP on ≥ 4/5 instances.
- **Claim 1b metric:** mean absolute error (raw gain units) of the
  down-child non-incident-row and column components, averaged over the two.
  EW uses its entity sums; DP its auxiliary heads. Same pass rule as 1a.
- **Claim 2 offline:** thresholded net per parent (τ per seed on
  1640–1644). Pass:
  - EW > 0;
  - EW − DP ≥ 0.10 × max(DP, 0), so if DP ≤ 0 this reduces to EW > 0;
  - EW > DP on ≥ 4/5 instances.
- **Solver checkpoint:** per arm, the seed with the best selection-set
  thresholded net, with its τ (as in Stage 3E). Frozen before any fresh
  instance is touched.
- The aggregate targets remove the missing-child-label problem on the
  recorded trajectories. They do **not** remove trajectory-selection bias:
  the recorded nodes come from A-3 and SB3 searches.
- **Limitation (kept explicit):** there is no matched trained EW without
  the transition. Ablation B is a diagnostic, not a causal test of the
  transition.

**Decision framework (user):**

| Outcome | Conclusion |
|---|---|
| 1 fails | close the architecture investigation |
| 1 passes, 2 fails | dynamics learned, insufficient decision utility |
| 2 offline passes, solver fails | offline improvement without a search benefit |
| solver passes vs A-3 and DP (≥ 6/8) | independent structured world-model contribution |
| claim 3 passes | practical acceleration |

**F. Pre-training correction: column selection** (feasibility finding,
2027-01-01; no model outputs involved).
- Building the entity labels showed that the 48 columns chosen by
  replacement attractiveness q carry only a median **27%** of the true
  column gain (matched down children, training instance 1600, 600
  children).
- Choosing by parent reduced cost, top 48 by 1/(|r_k| + 1e-3) among free
  columns with r_k ≠ 0, carries **79%**. The hybrid (24 + 24) carries 37%.
- With the q rule, ĝ_rem would carry most of the column gain by
  construction, i.e. the bypass that amendment C guards against.
- The selection therefore switches to the reduced-cost rule, which D3
  already found best for columns (R₆₄ = 0.86). q_k stays as a column
  feature. This applies identically to EW, EW-agg and DP.
- Row identity check on the labels: |Σ_non-incident y_i s′_i − stored
  other rows| ≤ 4.7e-7 and own rows ≤ 6.5e-8.

## 7. Result (2027-01-01) — claims 1 and 2 FAIL for EW; STOP per the stop rules

Setup:
- Scripts: `tools/stage5_features.py` (entity features and labels, 49,226
  matched label sets), `tools/stage5_train.py` (9 runs; about 3 min each)
  and `tools/stage5_analyze.py` → `results/stage5/offline_report.txt` /
  `offline_results.json`.
- Parameters: EW 59,798 vs DP 61,750 (62,404 with auxiliary heads).
- Run note: two parallel attempts lost workers to the memory limit. The
  missing runs were redone one at a time with identical code and
  settings; no run was selected or discarded on results.

Report instances 1645–1649 (exploratory), 3-seed means:

| Arm | Unrestricted recovery | Thresholded net (recovery) | 1a: down centred log-gain RMSE | 1b: down global-component MAE | Turnover MAE |
|---|---|---|---|---|---|
| EW | 21.1% | +0.0394 (21.4%) | 0.2127 | 0.0560 | 4.238 |
| EW-agg | 20.5% | +0.0381 (20.7%) | 0.2120 | 0.0556 | 4.236 |
| **DP** | **44.4%** | **+0.0814 (44.6%)** | **0.1901** | **0.0506** | **4.078** |
| (C-rel, Stage 3E) | 16.7% | +0.0319 (17.4%) | — | — | 4.333 |

**Claims** (EW vs DP):
- 1a: EW is 11.9% worse, lower on 0/5 → FAIL.
- 1b: EW is 10.7% worse, 0/5 → FAIL.
- 1c (turnover, reported separately): EW 3.9% worse, 0/5 → FAIL.
- Claim 2 offline: EW − DP = −0.042, EW better on 0/5 → FAIL.

**Diagnostics:**
- EW vs EW-agg: the entity labels add +0.0013 (better on 5/5, but tiny).
- ĝ_rem's share of ĝ↓ is 0.149. Below the 0.5 flag, so the entity path
  is not bypassed.
- Transition ablation:
  - shuffling s′ across candidates: recovery −88.5%, 1a 0.74;
  - the parent state s in place of s′: −36.1%.
  - EW depends heavily on its imagined states, but they make it **worse
    than pooling the same information directly** (distribution-shift
    caveat).
- Per-instance thresholded nets:
  - DP: +0.066 to +0.104;
  - EW: +0.017 to +0.053.

**Verdict** (user's framework): **EW fails to improve transition
prediction → close the architecture investigation.**
- No solver runs, per the stop rules.
- Within the tested design there is no independent structured world-model
  contribution.

**A separate, positive finding (not a pre-registered claim).**
- The *information* introduced in Stage 5 — priced-row and replacement-
  column entities with replacement pressure and parent prices — lifts a
  direct learned predictor from 17.4% to **44.6%** offline recovery
  (C-rel → DP).
- This is exploratory: the report set has been seen before, and DP was a
  control.
- Solver confirmation of DP would be a new, separately pre-registered test
  (learned strong branching, not a world-model claim). Its inference cost
  is about 1 ms (S3).
