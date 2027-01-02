# DP solver confirmation — pre-registration (committed before any fresh instance is touched)

2 January 2027. User-approved. This is a **learned strong branching**
claim, not a world-model claim.

**Policy:**
- The Stage 5 direct pooled predictor DP: A-3's 277 inputs + 18
  structural features + LP-entity / replacement-pressure features.
- Checkpoint and threshold frozen by the pre-registered Stage 3E rule: the
  seed with the best selection-set thresholded net.
  **DP seed 2, τ = 0.002062** (`results/stage5/dp_frozen_policy.json`).
- Deployed in numpy at deep nodes (depth > 3, ≥ 2 fractional) over A-3's
  top-3.
- Challenger = argmax of the exact floored log product over the non-A-3
  candidates. Override iff L̂_j − L̂_A-3 ≥ τ.
- Features are recomputed online exactly as `tools/stage5_features.py`
  (amendment F), from the float32-rounded LP state. An equivalence check
  against the stored features is done before any fresh run.

**Protocol:**
- Fresh medium seeds **750500–750507** (unused; reserved earlier for
  Stage 5).
- Arms: A3, DP, C2SB3 (exact SB3, as headroom).
- 2,000 nodes, parent basis, one process at a time, arm order shuffled per
  instance (`tools/revalidate_controlled.py`).

**Gates** (unchanged from Stage 3C/3E), DP vs A3:
- Δ LB ≥ **+0.35** pts at 1,000 nodes;
- Δ > 0 on ≥ **6/8** instances;
- mean Δ > 0 at matched ordinary LP work;
- measured per-deep-node overhead ≤ 0.5 ms, or ≤ 1 ms only together with
  the +0.35 pass.

**Also reported:**
- DP's share of SB3's headroom;
- the override rate;
- wall time at 2,000 nodes;
- equal-wall-time is a separate later claim.

The 6/8 count is a development screen, not a superiority claim.
