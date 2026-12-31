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
