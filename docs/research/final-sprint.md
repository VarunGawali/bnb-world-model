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
