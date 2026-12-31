# Modelling the mechanics of LP reoptimisation in CutWorld

31 December 2026 · Research decision after Stage 3E · Theory and published evidence only

## Questions

1. What breaks when a fractional basic variable is fixed, and what did our earlier tableau test omit?
2. Which derivatives describe a finite branch, and can we reject historical price directions analytically?
3. What is the smallest solver update an action-conditioned model could execute?
4. How can a candidate query constraints beyond its immediate neighbourhood?
5. What can be supervised and checked using only the current records?

## Summary

- **Model the repair caused by a fixing.** Initialise six hypothetical states at the true parent optimum. Enforce each fixing exactly. Propagate row deficits, changes in prices, and the resulting competition among remaining columns. The decoder should see the cost and the remaining violations of that proposed repair.
- **First derive a cheap, deterministic reference.** One matrix-free response to each of the three shortlisted columns gives an approximate global price direction, reusable with opposite signs for the two children. Score the finite move against the original LP. A screening identity below rejects useless directions.
- **A warning about hidden repetition.** In a nondegenerate square active system the exact linearised direction can reduce to a tableau direction. To add information, model what happens *after* another constraint becomes limiting. A more accurate first derivative alone cannot fix that.
- Do not add a second GNN, launch Stage 3C or collect pivot histories now. The next decision is whether existing training records support an informative, affordable corrective step. The direct predictor must receive the same new information.

## Decision context

[Stage 3E](../../results/stage3/stage3e_step2_analysis.txt) measured +0.497 points of initial gap closed at 1,000 nodes for exact top-three strong branching (SB3), +0.052 for the structured transition G and −0.008 for direct C relative to A-3. At matched ordinary LP iterations the corresponding changes were +0.436, +0.054 and −0.005. The +0.35 screen is about **70% of this panel's mean SB3 lead**. This ratio is descriptive. Offline regret recovery does not convert to solver progress at that rate.

The [in-solver means across instances reported for the learned arms](stage3a-plan.md#21-stage-3e-step-2-solver-result-both-learned-arms-fail-the-gate) were about 0.49 ms for C and 0.58 ms for G per deep node. Treat 0.5 ms as the **entire** primary incremental budget. The 1 ms fallback requires the quality gate. A new module has to replace work, run before expensive inference on a subset, or justify the fallback. An abstention after scoring all candidates saves no scoring time.

Our scope is the pure covering relaxation with the current common rows, nonnegative costs, and binary-variable bounds. Let x,y be an optimal primal and nonnegative row dual, v the objective, A the incidence matrix, s=Ax−b the slack, and r=c−Aᵀy. Fix a fractional j to d in {0,1}. Use raw LP gains throughout the mechanics. Only the controller applies the solver's cap, floor and tie rule. All proofs assume exact arithmetic and finite feasible LPs.

## 1. Basis sensitivity — predict what blocks the first repair

Write the parent in equality form with bounded row variables. Let B be its basis, N its movable nonbasic columns, S diagonal signs pointing inward from their bounds, and t≥0 their movement. With q the signed nonbasic reduced costs and w their available widths, the **exact** repair is

    min qᵀt     subject to 0 ≤ t ≤ w,      T = −B⁻¹ N S
    (Tt)_position(j) = d − x_j
    l_B − x_B ≤ Tt ≤ u_B − x_B.

This is substitution in the parent equations. Every feasible child is expressible in those coordinates even after its optimal basis changes. Degeneracy can give several minimisers. Dropping all basic bounds except the requested movement gives the [previous one-row knapsack](../../bnb_wm/solver/neural_bnb.py#L827). Its cheap movements can collectively violate many dropped bounds. The [Stage 2 record](stage3a-plan.md) puts that dense implementation at about 15 ms, with negative regret recovery. Repeating it as a neural scalar input has poor justification.

**A stronger analytical control.** Given the relaxed movement t₀, compute z=Tt₀ through one forward solve. If all basic bounds hold, the relaxation is exact. Otherwise retain a violated basic bound in the small repair LP. Its optimum lies between the original relaxation and the full child gain, by nested feasible sets. Adding a violated bound need not strictly increase the objective if the relaxation has alternate optima. This gives an interpretable target for a learned update — which additional bounds will restrict the cheap repair? Building that small LP online is not recommended under this budget.

**Feasibility of using it.** [HiGHS](https://github.com/ERGO-Code/HiGHS/blob/master/highs/Highs.h) exposes basic variables, transpose solves and forward solves in C++. Confirm Python bindings, basis ordering, row sign convention, scaling and live factor validity before assuming speed. Reusing factors could avoid [our dense LU](../../bnb_wm/solver/neural_bnb.py#L837), but three transpose solves, six reconstructions and Python handling remain unpriced. The [collector](../../tools/stage3_collect.py#L16) has primal/dual values and **box fixings**, without a complete ordered basis or its factors. Inferring the original basis from tightness is unreliable at degeneracy. Park this route until the cheaper route below is assessed.

## 2. Differentiable optimisation — distinguish local sensitivity from finite response

Let V(t) be the LP value with x_j fixed to t. By LP duality it is a supremum of affine functions of t, hence convex and piecewise linear on its feasible interval. V(x_j)=v. A zero subgradient at that minimiser is compatible with a kink or a large endpoint increase. The gain is the integral of the appropriate marginal prices across the full interval, including basis changes. For example, min |t−1/2| represented by an epigraph LP has zero in its subdifferential at 1/2 and both endpoint gains 1/2. A smooth approximation may have derivative exactly zero there.

**What differentiating a QP can supply.** On a fixed free set with redundant equalities removed, let R≻0 be a local curvature/metric and M the retained active equalities. The least-energy displacement satisfying Mz=0 and z_j=h is

    P = R⁻¹ − R⁻¹ Mᵀ(M R⁻¹ Mᵀ)⁻¹ M R⁻¹
    z = h P e_j / P_jj,       energy = h²/(2 P_jj),  if P_jj>0.

This follows from the constrained quadratic first-order equations. At a vertex the retained equalities may already determine every free variable, giving P_jj=0. There is no tangent direction for the requested move. Regularising or relaxing constraints creates a different problem. Its derivative may be a useful **feature**. It cannot be used as the exact LP gain. Avoid six embedded equality-constrained QP solves and backpropagating through a solver at each node.

### Exact screen for historical dual segments

The [negative historical-price analysis](../../tools/stage3_analysis_ab.py#L108) evaluated endpoints. Let p=y_old−y, h=−Aᵀp, and let D_child(α) be the box dual at y+αp with j fixed. Write I_i=[l_i,u_i] and Z={i:r_i=0}. Complementary slackness and directional differentiation of the piecewise-linear box minimum give

    D_child(0) = v
    D_child'(0+) = (d−x_j)h_j − sᵀp
                  − Σ_{i∈Z, i≠j} [ x_i h_i − min_{t∈I_i} t h_i ].

For nonzero r_i the minimising bound equals x_i. For a zero reduced cost one takes the endpoint minimising the directional term. Substituting b=Ax−s gives the expression above. Every subtracted term is nonnegative for a feasible ray. Slack rows have y_i=0 and therefore p_i≥0 there.

**Consequence.** The fixing's direct benefit must pay for disturbing all the other marginal variables and slack rows. For a given nonzero h_j at most one sibling can have positive slope along that same ray. If the right slope is nonpositive, concavity excludes any improvement over the entire feasible segment. If positive, the best dual lower estimate occurs at 1 or a breakpoint −r_i/h_i in (0,1), with 0 included. Sort these kinks or evaluate the finite objective directly. A zero endpoint gain alone cannot exclude an interior lift.

For an arbitrary p, restrict α so prices remain nonnegative. Use a finite proposed step or the feasible interval, checking all signs. In floating point use bands for zero reduced costs, and mark borderline slopes indeterminate. Saved float32 LP data are suitable for feature research only. The [earlier 64-vector result](stage3a-plan.md) and the sum of directional penalties make a deployed history scan a low priority.

### Worked example — endpoints can miss the entire gain

Take the three edge-covering inequalities x₁+x₂≥1, x₂+x₃≥1, x₃+x₁≥1 with unit-cost columns. Add two columns covering all three rows at costs 1.60 and 1.65, with all variables in [0,1]. This deliberately small, unpresolved example illustrates breakpoints. The parent optimum is 1.50 with the three original variables at 1/2, both extra variables zero and all three prices 1/2. Fix x₁=0. Buying the 1.60 column is feasible.

Consider y(t)=(0.5+t, 0.5−t, 0.5+t) for 0≤t≤0.5. At t=0.5 these prices are optimal for another box with x₁ and both extra columns fixed to zero. In the child of interest x₂ and x₃ retain zero reduced cost, and the two extra reduced costs become 0.10−t and 0.15−t. Thus

    D_child(t) = 1.50 + t − max(0,t−0.10) − max(0,t−0.15).

The endpoints give 1.50 and 1.25. Retaining the better endpoint predicts zero lift. Between 0.10 and 0.15 the bound is 1.60, proving the full 0.10 gain by equality with the feasible solution. The moving price direction is useful precisely until substitute columns absorb its benefit. This establishes possibility, with no claim about the frequency of such rays in CutWorld.

## 3. Neural algorithmic reasoning — a transition with explicit state

A useful model must predict **how the first disturbance is repaired**. The order matters. Clamping the down child may create deficits. Clamping the up child can leave every row feasible while creating costly surplus. A deficit-only model ignores the opportunity to release expensive columns. Preserve signed slack, prices and remaining movement capacity.

Here is a deterministic reference using a primal–dual hybrid gradient (PDHG) ordering. Initialise x⁰ by clamping the parent, y⁰=y, and extrapolated x̄⁰=x⁰. For each candidate and side, use the child box I′.

    yᵏ⁺¹ = [yᵏ + σ(b−A x̄ᵏ)]₊
    xᵏ⁺¹ = project_I′(xᵏ − τ(c−Aᵀyᵏ⁺¹))
    x̄ᵏ⁺¹ = 2 xᵏ⁺¹ − xᵏ

For the standard fixed-step scheme take τσ‖A‖₂² < 1. This is a reference convergence condition, with no promise that two iterations approximate a child solution. The first residual is available as −s+(x_j−d)A_:j. A price step changes reduced costs at overlapping columns. The next primal displacement transmits the disturbance to additional rows. This is an actual second optimisation update **inside a single branch**, distinct from taking a second branching action as in Stage 2C.

**Learnable version, only if justified.** Produce bounded positive step multipliers from shared parent features or learn a residual on the second price displacement. Enforce the child box and nonnegative prices after each step. Keep both siblings on shared weights. Decode only the remaining raw gain beyond the best realised dual lift. Keep the same centred log-product objective, and expose slack, dual gap and movement summaries for inspection. A learned update can lose PDHG's convergence guarantee. A fixed two-step predictor has no claim to solve the LP. Start with a deterministic step control and a direct head on exactly its features. A trained transition must improve on both.

A pass over all six sides costs O(6 nnz(A)) per sparse multiply and O(6(m+n)) state in addition to A. At about 25k nonzeros, two full updates involve up to 600k coefficient-lane visits for four multiplies, before projections and decoding. Batch the six columns and exploit the initial rank-one residual. This is a work count, not a latency estimate. Large GPU batch results cannot be used to price this small CPU batch.

## 4. Global representation — query the current marginal columns

The [structural feature audit](stage3a-plan.md#101-feature-implementation-bnb_wmstruct_featurespy) found that on this generator two-hop rows cover essentially the remaining graph. Subtracting local counts from global totals cannot recover which sets of marginal columns share the same pattern of tight rows. [The odd-cycle example](branch-response-theory.md) explains why this matters. General GNN representation results give no fixed-depth or inference-budget guarantee.

**Proposed direction generator.** Let P index strictly positive parent prices and F the currently free fractional columns. Form M=A[P,F]. For j in F, let a=M_:j. Set p to zero outside P. On P solve the following *surrogate* for a price change that disturbs other fractional columns as little as possible.

    minimise  Σ_{k∈F, k≠j} (M_:kᵀp)² + λ‖p‖²     subject to aᵀp = 1, λ>0.

Here the first term means the sum of squared inner products with columns of M other than j. Adding (aᵀp)² changes the objective by a constant on the constraint. With K=MMᵀ+λI the solution is

    u_j = K⁻¹ a,       p_j = u_j / (aᵀu_j).

This follows by one Lagrange multiplier. Skip an empty support or zero a. All three candidates share the same operator. The down child uses +p_j and the up child −p_j. Then h_j equals −1 and +1 respectively. The direct slope benefits are x_j and 1−x_j. Because P rows are tight, the slack penalty vanishes. Other zero-reduced-cost columns still pay the asymmetric penalty in §2, including those at bounds. This explains why small squared disturbance need not imply a useful step.

**What is new relative to the old tableau experiment?** For square invertible M at λ→0, p_j tends to M⁻ᵀ e_j. In the corresponding nondegenerate active basis this is the familiar marginal tableau direction. A rebranded inverse is therefore a weak novelty claim. The opportunity is in **finite movement and rerouting**. After moving, the active constraints and reduced costs can change. A different column can hit zero reduced cost, or a priced row can lose its price. Re-evaluate the child residual and take a projected repair step (§3) with this changed state. A static score that never updates the coupling is the relevant comparator.

**Cost guard.** The inverse is notation only. A matrix-free product Z ↦ M(MᵀZ)+λZ costs O(3 nnz(M)) for three columns up to constants. One conjugate-gradient iteration from zero gives a multiple of a, which disappears under normalisation. **Two iterations** are the first that can generally use a different direction from a itself. Early termination gives an approximation. Recompute the exact directional penalties on the full current LP. A dense inverse, a new factorisation for each child or a scan over every past node is outside the proposed design. Even this smaller construction might be too expensive.

## 5. Optimisation-informed learning — track uncertainty in the repair

Use the original LP to distinguish mechanically credible predictions. For child box I′, any y′≥0 gives the dual estimate

    D′ = bᵀy′ + Σ_i min_{t∈I′_i} (c−Aᵀy′)_i t.

For any feasible child primal x′, define L=max(0,D′−v), H=cᵀx′−v. Then L ≤ true raw gain ≤ H. Their gap measures unresolved work. Infeasible intermediate primal values do not supply H.

**A cheap feasible upper reference for this problem family.** In pure binary unit-demand Set Cover with only box fixings, the up child can set x_j=1 and keep everything else. For down, set x_j=0. For each newly deficient row i let C_i be its remaining coverage. Because j was fractional, 0<C_i<1. For each other column k covering that row raise it to at least x_k/C_i, using the maximum requirement across affected rows. This is ≤1 since x_k≤C_i. A fixed-zero column stays zero and a fixed-one column cannot occur in a deficient row. Each deficient row obtains coverage at least one and all others remain covered. The construction takes work proportional to the nonzeros in affected rows. A loose upper estimate is possible. This argument does not cover arbitrary cuts, packing constraints or changed demands.

This reference differs from the discarded zero reduced-cost repair feature. It constructs an actual primal repair and prices the resulting full cost. When other columns can be reduced cheaply its upper bound may be large. It is an analytical diagnostic, with no measured ranking benefit.

**Controller and supervision.** Apply the same monotone floor and cap to the endpoints, then multiply paired lower and upper endpoints separately. If one lower product exceeds both competing upper products the exact SB3 choice follows in exact arithmetic. Overlapping intervals imply no conclusion. A predicted scalar inside an interval can be decoded by interpolation or a bounded residual. Preserve a direct paired-gain comparator given the same endpoints. Use G's decomposition as optional supervision only. A model earns credit for dynamics if an updated state improves a second query such as successor turnover and also improves decision quality beyond that comparator. All bounds above are for research and ranking. No learned state, float32 reconstruction or approximate interval may authorise solver pruning.

## Recommendation and stopping rules

| Priority | Proposed work | What it distinguishes | Stop condition |
|---|---|---|---|
| 1 | One **saved-data-only** review of the slope, first blocking event and remaining product interval on training parents | Whether a candidate gains information from distant marginal columns beyond a local direction | If lifts are absent, identical or unrelated to within-parent errors, drop that direction generator |
| 2 | Only if justified, one bounded repair update after the first event, with deterministic and direct controls | Whether modelling the change in active constraints actually improves decisions | Stop if new features alone explain the gain, the second query fails or total cost is implausible |
| 3 | Live basis reconstruction only if the above exposes important missing basis information | Whether native sparse factor reuse can replace the dense implementation | Requires separate approval and access to the live solver |
| Defer | Full differentiable solver, learning pivot sequences, new encoder, tree rollouts | High cost or additional labels without current evidence | Reconsider only if a cheaper response has demonstrated value |

**Minimal future protocol, not run.** Use a frozen training-only sample balanced across the A-3 and SB3 trajectories. Compare equal-norm local a, the proposed normalised direction, and historical segments as a diagnostic reference. Fix λ and numerical tolerances in advance. Use identical price budgets for the comparisons. For each direction distinguish failure at the initial slope, tiny movement to the first kink, and failure after a useful first move. Record raw directional lift, nonzero and distinguishing rates, interval width, pairwise ordering and association with G's remaining centred *log-product* errors. Use out-of-fold predictions if available, otherwise reserve the existing selection panel for an exploratory residual check. Avoid interpreting in-sample residual correlations as independent evidence. Report per instance. No solver work or fitting is required to assess the analytical features.

If actual child gains are already large compared with every reachable dual lift, distinguish failure of the direction from failure of the objective. The gains still define useful targets. A ray can be useless even when the full high-dimensional child dual improves substantially. No positive result on local labels proves faster search. Preserve the same matched-node, ordinary-work and end-to-end equal-time checks, including A-3 with identical diving. The final claim against SCIP still requires a matched solver comparison.

## Primary sources and scope of the evidence

The equations and proposed screening protocol above are derivations for CutWorld. The following sources motivate individual pieces. Their results do not establish performance of this combination.

| Area and source | Problem, method and relevant evidence | Implementation where available |
|---|---|---|
| 1 · [Huangfu & Hall, 2018, parallel dual revised simplex](https://arxiv.org/pdf/1503.01889) | Describes transpose solve, pricing, ratio test and forward solve with sparse basis updates. Benchmarks parallel variants against sequential simplex. The distinction between sparse factors and rebuilding a dense inverse matters here. | [HiGHS](https://github.com/ERGO-Code/HiGHS) |
| 1–2 · [Boyd & Vandenberghe, 2004, Convex Optimization §5.6](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) | Perturbation theory and dual multipliers supply supporting inequalities and local sensitivity under regularity. A supporting inequality can remain loose for a finite change. | Theory |
| 2 · [Amos & Kolter, ICML 2017, OptNet](https://arxiv.org/pdf/1703.00443) | Differentiates QP optimality conditions using solver factors, including a mini-Sudoku demonstration. Almost-everywhere differentiability under their assumptions does not cover arbitrary degenerate LPs. | [qpth](https://github.com/locuslab/qpth) |
| 2 · [Agrawal et al., NeurIPS 2019, Differentiable Convex Optimization Layers](https://arxiv.org/pdf/1910.12430) and [cone differentiation](https://arxiv.org/pdf/1904.09043) | Affine–solver–affine differentiation of parametrised convex problems, including linear ML examples. Differentiating a solve still requires a solution and regularity. | [cvxpylayers](https://github.com/cvxgrp/cvxpylayers) |
| 3 · [Veličković et al., ICLR 2020, Neural Execution of Graph Algorithms](https://arxiv.org/pdf/1910.10593) | BFS, Bellman–Ford and Prim execution. Aggregation and intermediate supervision affect extrapolation compared with other graph architectures. No direct LP speed claim. | Paper |
| 3 · [He & Vitercik, ICML 2025, Primal-Dual Neural Algorithmic Reasoning](https://arxiv.org/pdf/2505.24067) | Includes Set Cover and vertex cover. Supervises primal–dual approximation trajectories and compares learned solutions with classical teachers. Our target is fractional reoptimisation under an intervention, a different task. | [PDNAR](https://github.com/dransyhe/pdnar) |
| 3–5 · [Applegate et al., NeurIPS 2021, PDLP](https://arxiv.org/pdf/2106.04756) | Scaling, restarts and adaptive steps for PDHG. On 383 MIPLIB-derived LPs, reports 6.3× geometric mean solve-time reduction vs SCS at the stated tolerance. This comparison says nothing about two steps vs warm simplex. | [OR-Tools PDLP](https://github.com/google/or-tools/tree/stable/ortools/pdlp) |
| 3–5 · [Li et al., 2024, PDHG-Net](https://arxiv.org/pdf/2406.01908) | Unrolls primal–dual updates for LP warm starts. Reports gains over PDLP on PageRank. Our six nearby siblings already start from an optimal parent. | [PDHG-Net](https://github.com/NetSysOpt/PDHG-Net) |
| 3–5 · [Blin et al., 2026 preprint, BatchLP §5 and Table 1](https://arxiv.org/pdf/2601.21990) | Direct strong-branching precedent. One Set Cover row with 1,000 rows, 2,000 columns, density 0.05 and 116 candidates reports 0.06 s on B200 vs 0.31 s for eight-thread dual simplex. The benchmark is an entire root batch. Do not extrapolate to three candidates on CPU. | cuOpt 26.02 as reported |
| 4 · [Chen et al., 2023 revision, On Representing LPs by GNNs](https://arxiv.org/pdf/2209.12288) | Representation results for LP feasibility, boundedness and solution maps, with empirical examples. Existence does not determine the depth or data needed. | [GNN-LP](https://github.com/liujl11git/GNN-LP) |
| 4 · [Chen et al., 2025 revision, Rethinking the Capacity of GNNs for Branching](https://arxiv.org/pdf/2402.07099) | Ordinary message passing can fail to distinguish MILPs with different SB scores. Gives positive results for a restricted class and stronger second-order models. Their Set Cover training fit is distinct from held-out solver performance. | Paper and proofs |
| 4 · [Qian & Chételat, AISTATS 2024](https://proceedings.mlr.press/v238/qian24a/qian24a.pdf) | Graph emulation of interior-point steps, including Set Cover relaxations. Reports objective accuracy and feasibility separately, with violations worsening on larger instances. Motivates residual channels as well as predictions. | [IPM-MPNN](https://github.com/chendiqian/IPM_MPNN) |
| 5 · [Klamkin, Tanneau & Van Hentenryck, 2024, Dual Interior Point Optimization Learning](https://arxiv.org/pdf/2402.02596) | Dual completion improves proxy quality against unstructured alternatives on parametric power-flow problems. This motivates evaluating the dual objective after feasibility repair. Their gaps concern full objectives, while we need small sibling differences. | Paper |
| Controller · [Strang et al., PlanB&B, 2026 revision](https://arxiv.org/pdf/2511.09219) | Prior work learns B&B transitions for tree planning and compares with imitation and RL on four MILP families. Our proposed internal updates stay within a single LP intervention. | Paper |

No source reviewed establishes a uniqueness or novelty claim. No model, benchmark or saved-data calculation was run for this review.
