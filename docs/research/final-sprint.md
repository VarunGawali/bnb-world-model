# Final research sprint (user decision 2027-01-01) — specification committed before execution

No new architecture and no solver runs until these results are reviewed.
The 0.5 ms target and the solver gates are unchanged.

## S1 — G component-loss fix (retrain; offline)

- New arm **G-rel2** = G-rel with the component loss on residuals
  normalised by the training s.d.:
  huber(ĉ / σ, c / σ) instead of huber(ĉ, c / σ).
  - ĉ is now in raw gain units, consistent with ĝ = Σ ĉ.
  - Everything else unchanged: architecture, split, relative objective,
    β = 0.3, 3 seeds, early stopping on selection argmax regret.
- Evaluation as in Stage 3E Step 1 (`tools/stage3e_analyze.py` + G-rel2):
  - τ per seed on 1640–1644;
  - report on 1645–1649 (exploratory);
  - unrestricted and thresholded;
  - against C-rel and G-rel.
- D2 component oracles recomputed with G-rel2.

## S2 — replacement-pressure diagnostic (saved data; the 4,000-pair Stage 4A.2/4A.3 sample)

- **Down child (j → 0):**
  - deficit d = [x_j a_j − s]₊;
  - replacement attractiveness q_k = (Aᵀd)_k (u_k − x_k) / (ε + r_k⁺), k ≠ j,
    ε = 0.01 (fixed, no sweep);
  - row pressure p = A q.
  - Two variants:
    - (a) q over nonbasic columns only (r_k > 0), with fractional
      zero-reduced-cost columns excluded;
    - (b) fractional columns included (denominator ε).
- **Up child (j → 1), exploratory 2-step analogue:**
  - excess e = (1 − x_j) a_j;
  - decreasable coverage q_k^dec = (Aᵀe)_k x_k over fractional columns;
  - induced deficit d₂ = [A q^dec − s]₊ on rows not incident to j;
  - then q and p as for down, from d₂.
- Score for non-incident priced rows: y_i × p_i, plus p_i alone.
- Gain-weighted recall R_K (K = 16, 32, 64) of non-incident rows, against
  random, weight, proximity and the 4A.3 proposed score, by side.
- **Bar:** pressure beats random and all earlier scores on non-incident
  down-child rows at K = 32.

## S3 — cost benchmark (in the A-3 solver, run alone)

- At each deep node, for six children:
  - all priced rows (about 141) with about 8 row features, including
    candidate pressure;
  - 48 filtered columns (top by pressure / |r|) with about 8 features;
  - per-entity MLP 8 → 32 → 1 (untrained), batched;
  - economic aggregation and product ranking.
- Reported:
  - the full incremental cost (features, filter, inference, aggregation);
  - the same plus the existing StructCache feature pass.
- 2 instances × 1,000 nodes, numpy. Nothing else runs concurrently.

## Results (2027-01-01)

### S1 — G fix

Files: `tools/stage3_train.py rel2` and `tools/stage3e_analyze.py --with-grel2`
→ `results/stage4/sprint_s1.txt` / `.json`; D2 →
`results/stage4/sprint_s1_d2.json`.

- **Components are now calibrated in raw units.** Seed 0, selection set,
  MAE for own rows / other rows / R:
  - G-rel: 0.093 / **0.156** / 0.067. It predicted a mean of 0.32 for
    other rows against a true 0.18.
  - G-rel2: 0.066 / **0.050** / 0.048, with means matching the truth.
- **Decisions do not change:**

  | | Unrestricted | Thresholded | Attribution vs C-rel |
  |---|---|---|---|
  | G-rel2 | 17.6% | 17.8% | G-rel2 − C-rel = +0.0010; 3/5 instances; turnover +1.5% → **not attributed** |
  | G-rel | 18.2% | 17.9% | — |
  | C-rel | 16.7% | 17.4% | — |

  The offline gate passes (beats G + τ on 5/5).
- **D2 recomputed with G-rel2:**
  - recovery from A-3 to SB3 regret: G-rel2 16.4%, O1 33.9%, O2 57.3%,
    O3 57.5%, **O4 82.7%** (was 74.3% with G-rel);
  - D4a: α = 0.25 gives 65.8%.
- The scaling bug distorted the component outputs but not the decisions.
  Global information remains the missing ingredient.

### S2 — replacement pressure: PASS on down children

File: `results/stage4/sprint_s2.txt`. Gain-weighted recall of non-incident
priced rows.

| Down children (non-incident share of g 0.52) | K = 16 | K = 32 | K = 64 |
|---|---|---|---|
| random | 0.120 | 0.242 | 0.477 |
| best earlier score (proximity) | 0.140 | 0.273 | 0.523 |
| pressure, nonbasic only (a) | 0.176 | 0.319 | 0.565 |
| **pressure incl. fractional columns (b)** | **0.305** | **0.484** | **0.735** |
| y × pressure | 0.019 | 0.073 | 0.302 |
| hindsight | 0.979 | 1.000 | 1.000 |

- Bar met: 0.484 > 0.273 at K = 32. Roughly 2× random and earlier scores.
- Weighting by price hurts: rows that go slack tend to carry *low* prices.
- Up children (2-step analogue): 0.28 vs 0.24 random at K = 32, i.e.
  marginal. The non-incident share is only 0.16 there anyway.

### S3 — cost: over budget

Files: `results/stage4/sprint_s3.json` and `sprint_s3_noup.json`.
- Setup: in solver, run alone, 2 × 1,000 nodes, 1 thread, untrained
  weights. The six children are batched into four sparse products.

| Variant | Features | Inference | **Entity total** | + StructCache |
|---|---|---|---|---|
| as specified (with up 2-step pressure) | 0.82–0.85 ms | 0.21–0.24 | **1.03–1.09 ms** | 1.17–1.24 |
| without up pressure | 0.69–0.72 | 0.20–0.23 | **0.89–0.96 ms** | 1.03–1.11 |

- Per-instance cache build: 32–37 ms.
- The floor is four sparse products of about 55 µs each (warm), plus
  assembling about 840 row and 288 column feature vectors. About 2× the
  0.5 ms target. It would only fit the 1 ms conditional fallback, and only
  without the up-pressure term and without G's current feature path.

### Reading against the user's decision rules

- The mechanism is identified and partly screenable.
  - Down children: replacement pressure finds about half of the slackening
    distant rows' gain at K = 32.
  - Columns are found by reduced cost.
  - Exact global components would give 74–83% offline recovery.
- The structured-supervision question is resolved: fixing G's units did
  not change decisions, so the earlier G-vs-D verdict is not an artefact of
  the bug.
- **Cost is the binding constraint.** A full entity scorer costs about
  1 ms as implemented, above the 0.5 ms target, and no model has been
  trained on it.
- Step 5 (implement one final model) is the user's call, with this cost
  evidence.
