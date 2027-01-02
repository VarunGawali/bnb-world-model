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

## Result (2027-01-02)

Data: `results/interventions/dp_confirm.jsonl` and
`dp_confirm_analysis.txt` (`tools/dp_confirm_analyze.py`).
- 24/24 runs, sequential.
- No hash mismatches or thread violations; certification ok.
- Online features verified beforehand: 100% argmax agreement with the
  trained model on 300 stored parents, |Δ log gain| p99 7e-4.

**Gap closed vs A-3:**

| | @250 | @500 | @1,000 | @2,000 | matched LP work |
|---|---|---|---|---|---|
| DP − A3 | +0.27 (8/0) | +0.22 (7/1) | **+0.39 (8/0)** | +0.33 (8/0) | **+0.375 (8/0)** |
| C2SB3 − A3 (headroom) | +0.49 | +0.51 | +0.75 | +0.69 | +0.65 |

- Per instance at 1,000 nodes: +0.43, +0.51, +0.20, +0.34, +0.45, +0.09,
  +0.60, +0.50.
- DP recovers **52%** of exact SB3's headroom. It overrides A-3 at 46% of
  deep nodes.
- **Overhead:** 1.58 ms per deep node (max instance 2.0 ms). Wall time at
  2,000 nodes: 39.0 s vs 33.0 s (+18%); SB3 172.5 s.

**Pre-registered verdict: FAIL, on the overhead criterion only.**
- Quality gates all pass: Δ ≥ +0.35 (+0.39); 8/8 ≥ 6/8; matched work
  +0.375 > 0.
- The overhead allowance (0.5 ms, or ≤ 1 ms with a +0.35 pass) is
  exceeded at 1.58 ms.
- This is the **first learned arm to pass the solver-quality gates on fresh
  instances**. It is a learned-strong-branching result, not a world-model
  result.

**Descriptive equal-wall-time check** (not pre-registered):
- At A-3's 2,000-node time, DP − A3 = **−0.67** (1/7). At half that time,
  −0.47 (4/4).
- The inference cost outweighs the better decisions at equal time, so it
  is not a practical acceleration as implemented.
