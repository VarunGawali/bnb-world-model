# CutWorld • What can a world model add before branching?

29 December 2026 · Research and development analysis, no new solver runs

1. What information would a latent transition supply before the solver chooses a split?
2. How much would knowing both outcomes change the decision on A-3's own states?
3. Can the same response guide cutting planes or tighten an open tree safely?
4. Which comparison would distinguish useful dynamics from cheaper imitation?
5. What should we test if the current single-variable actions leave too little room?

## Summary

- Keep the research objective fixed. Simulate competing actions in latent space, plan using the resulting children, and improve an exact solver at equal time. A-3 is the baseline. Periodic diving can improve incumbents independently.
- **First test the decision with real children.** Exact product reranking of A-3's first three variables captures 76% of the reduction in teacher regret available from five. The effect on proof progress remains unknown.
- **The model should predict how both child LPs respond before either is solved.** Its first test beyond imitation should be whether a predicted child supports a second intervention on that child. Accurate scores alone support a branching predictor claim.
- The same responses can support a different decision, choosing an inequality. In a retrospective test even perfect selection with paid LP verification lost on average to continuing the search. Defer routine verification at every node.
- If ordinary splits stall, test a small number of two-column disjunctions with real LPs. Expand the action space before spending more on training.

## What remains open

[Corrected single-thread, parent-basis results](../../results/latent_corr/revalidation_medium_parent_analysis.txt) on ten medium instances at 300 seconds give A-3 55.23% closure, PC-0 46.36% and default SCIP 32.89%. Closure uses the common root LP and best observed feasible cost as reference. A-3's proven gap was 12.56% against 15.94% for SCIP, but the primal gap was 2.12% against 0.12%. No instance closed. The original endpoints remain time to proof on easy and solution quality plus proof progress at 300/600 seconds on medium/hard.

A-3 runs v3 through depth 3, then scores using cached context and the **current** LP. A learned update that gets the actual child LP is competing with a system that already observes most of the useful change. In the [anchor confirmation](../../results/latent_corr/anchor_solver_confirm_analysis.txt) pretrained dynamics failed attribution against copy, a new transition and frozen random weights. That panel predates the basis fix. The [basis audit](../../results/latent_corr/collector_basis_audit_analysis.txt) found stable SB winners in its sample despite some dual and feature differences. A fresh timing comparison is needed for a new system.

The earlier branching tests used a different shortlisting policy or intervened only near the root. The shallow two-step product pilot found no advantage, the minimum aggregation hurt, and one forced root choice did not persist. The every-depth comparison of exact top-five strong branching (SB) against full v3 gained about 0.51 points at 1,000 nodes. It does **not** measure the gain against A-3. The [corrected near-tie study](../../results/latent_corr/neartie_medium_analysis.txt) showed only 1.16% iteration savings over SB at 95% quality. This rules against using child pivot counts to resolve close scores here. It leaves the quality of the split itself open.

## New analysis on the corrected probes

Run `python tools/branch_response_audit.py` from the repository root. [Code](../../tools/branch_response_audit.py) · [output with instance ranges](branch-response-audit.txt) · [collector](../../tools/neartie_screen.py). The input is the tracked file `results/latent_corr/neartie_medium.jsonl`. This is exploratory reuse of seeds 750100–750109. The independent units are ten instances. Ranges in the output are across-instance extremes. Treat neither nodes nor sibling outcomes as independent replications.

### How much of the teacher can three actions recover?

Let each candidate produce down/up LP gains g₀ and g₁. Use the logged product P = g₀g₁ and regret 1 − P(chosen)/max P over all candidates. The first k come from A-3 before any probes. Every twentieth eligible deep node has exhaustive labels (990 nodes). The cost column uses all 19,850 deep nodes, summing the logged isolated LP times for both directions. It excludes neural inference. All top-five probes had successful statuses and none of their stored gains reached the floor or incumbent cap.

| k | Contains a full SB winner | Regret after perfect product selection | Mean probe ms/node |
|---:|---:|---:|---:|
| 1 | 28.2% | 0.2103 | 29.8 |
| 2 | 45.7% | 0.1135 | 58.3 |
| 3 | 55.7% | 0.0817 | 86.6 |
| 4 | 64.7% | 0.0576 | 114.7 |
| 5 | 71.5% | 0.0410 | 142.6 |

A-3 needs **zero** speculative LPs to choose its first candidate. The k=1 time measures verifying that choice. The fraction (0.21031 − 0.08170)/(0.21031 − 0.04101) is 76.0%. Five remove 80.5% of the initial product regret. On all deep nodes the best product of five changes A-3's choice 63.1% of the time. Neither figure measures elapsed-time savings.

Within those five, using just the up gain, down gain, sum or minimum gives full-set product regret 0.295, 0.194, 0.235 or 0.171 respectively. Product is the teacher by definition, so this comparison diagnoses information loss only. Even a direct scalar model could learn the product.

**Precision requirement.** If both positive gains are predicted within a multiplicative factor f in either direction, each product lies within factor f². A sufficient condition for preserving the winner is P₁/P₂ > f⁴. Only 42.1% of the five-way contests satisfy this at f=1.05, and 14.9% at f=1.10. The rest can still rank correctly. Measure the loss from a wrong pick and train on within-node margins. Absolute objective error can conceal a large error on the increment.

### A second use of the same siblings

For minimisation at a parent of value v, take any **valid local** lower bounds L₀,L₁ on the two binary branches. Every integer feasible solution below that parent satisfies

    cᵀx ≥ L₀ + (L₁ − L₀)xⱼ.

At xⱼ=0 or 1 this is the corresponding bound. With both finite exact LP optima, adding this single inequality to the parent LP gives optimum exactly min(L₀,L₁). The RHS never goes below that minimum and the weaker child's optimiser attains it. Multiple inequalities may interact. The inequality is redundant inside its own two LP children, so a useful extra inequality would generally come from another split. Related prior art appears in Kılınç et al. and Roland et al. below.

The product and max-min choices differ on **58.46%** of deep nodes. Average one-inequality lift in raw cost units is 0.324 for A-3's split, 0.481 for the best minimum among five and 0.460 for the best excluding A-3. On 79.1% of nodes a different split has a stronger minimum. This is an opportunity for proof bounds, with no implication that max-min branching is better.

### Does local lift survive the minimum over open nodes?

Reconstruct the lazy best-bound queue at nodes 1,500 and 2,000 from the recorded node IDs and processing order. The audit checks membership counts, the final minimum against the solver trace within 1e−7, and replay of the intervening 500 expansions. Group open children by parent. Replace each inherited parent value by that parent's best available split floor, counted once even if both children remain. Keep the queue membership fixed. These are hypothetical lifts in objective units, **not certified bounds**.

| Checkpoint | A-3 split | Product winner | Best minimum | Best minimum excluding A-3 |
|---|---:|---:|---:|---:|
| 1,500 | 0.0824 | 0.1444 | 0.2455 | 0.2292 |
| 2,000 | 0.0914 | 0.1143 | 0.2339 | 0.2165 |

A-3 gained 0.2513 in the next 500 nodes after 1,500. The mean logged LP budget for those nodes was 7.26 s. Spend that same instance-specific LP budget in ascending parent-bound order, stopping at the first unaffordable pair or when no remaining parent can change the minimum. Compare the resulting minimum with actual A-3 at 2,000.

| Retrospective selection and cost charged | Mean difference | Wins / 10 |
|---|---:|---:|
| A-3 choice, pay for one pair | −0.1688 | 0 |
| Perfect product selection, pay for one pair | −0.1069 | 0 |
| Perfect max-min selection, pay for one pair | −0.0142 | 4 |
| Same plus 1 ms per checked parent | −0.0161 | 3 |
| Same plus 3 ms | −0.0237 | 2 |
| Evaluate all five and use best minimum | −0.1941 | 0 |

This comparison grants foresight about the best split, but fixes processing order and forbids reuse of LPs in later expansions. It is neither a bound on all schedules nor a timed solver result. It omits non-LP costs on both sides. Iteration fidelity is strong, individual seconds are noisier. A different search order, retained bases or cheaper valid certificates could change the result. The data do not justify running two extra LPs routinely for a floor.

## Primary literature and novelty boundaries

Links go to primary texts or the publisher. A dash means a release was not verified here. Preprint dates refer to the version consulted. No external speedup is used in the cost model.

| Primary source | Venue/year | Task and method | Comparison and implication | Code |
|---|---|---|---|---|
| [Gasse et al., Exact Combinatorial Optimization with Graph Convolutional Neural Networks](https://arxiv.org/pdf/1906.01629) | NeurIPS 2019 | Bipartite GCNN imitates SB on four MILP families including Set Cover | Compares branching rules on time and nodes. Include a direct imitation control with corrected labels. | [Authors](https://github.com/ds4dm/learn2branch) |
| [Gupta et al., Hybrid Models for Learning to Branch](https://arxiv.org/pdf/2006.15212) | NeurIPS 2020 | Root GNN context plus cheap current features in CPU branching | Reduces repeated GCNN inference on MILPs. A-3 is a strong implementation of a related idea. | [Authors](https://github.com/pg2455/Hybrid-learn2branch) |
| [Strang et al., PlanB&B](https://arxiv.org/pdf/2511.09219) | Preprint v4, 2026 | MuZero-style model predicts successors for planning in depth-first B&B | Learned policies can improve tree size with lower SB alignment (Table 2 and solver experiments). Tree size under DFS does not establish best-bound wall time. Sibling simulation is prior art. | — |
| [Schrittwieser et al., MuZero](https://arxiv.org/pdf/1911.08265) and [Grimm et al., Value Equivalence](https://arxiv.org/pdf/2011.03506) | Nature and NeurIPS 2020 | Game planning with reward, value and policy supervision. Bellman equivalence for selected test functions and policies | A model can preserve planning queries without reconstructing observations. CutWorld needs explicit tests of both children because proof requires covering both sides. | — |
| [Chen et al., Rethinking the Capacity of GNNs for Branching](https://arxiv.org/pdf/2402.07099) | Preprint v3, 2025 | Representability of SB on MILPs | Constructs indistinguishable cases for message passing and proves stronger results for second-order GNNs. This motivates action-specific interaction features, without proving a bottleneck in this generator. | — |
| [Dey et al., Full Strong-Branching](https://arxiv.org/pdf/2110.10754) and [Cheng & Basu, Theoretical Challenges](https://arxiv.org/pdf/2601.23249) | Preprints 2021 and 2026 | SB tree-size analysis and perturbations of branch-and-cut policies | Positive special cases and adverse constructions. Tiny decision changes can have large tree effects. Validate against actual proof progress. | — |
| [Yang, Dilkina, Boland & Savelsbergh, Learning Generalized Strong Branching](https://optimization-online.org/wp-content/uploads/2020/02/7626-1.pdf) | [EJOR 2022](https://doi.org/10.1016/j.ejor.2021.11.050) | Single and paired variables in covering, packing and knapsack, with learned selection | Set Cover Table 13 aggregate seconds for default CPLEX, learned SB and learned GSB are 12,759, 6,117 and 5,995. The extra saving over learned SB is about 2%, with reversals by subset. | — |
| [Mexi et al., Probabilistic Lookahead Strong Branching](https://arxiv.org/pdf/2312.07041) | Preprint v4, 2024 | Stochastic abstract branching model to stop probing adaptively | Studies solver work and time against existing SB stopping. A cheap adaptive probing rule is a required control if using exact probes selectively. | [SCIP fork cited](https://github.com/matbesancon/scip) |
| [Bayramoğlu et al., Sparse Learning for Branching](https://arxiv.org/pdf/2604.00094) | Preprint 2026 | Cheap sparse scoring on standard MILP generator families | Table 4a medium Set Cover reports roughly 40 s for QL, 60 for SCIP, 48 for GPU GNN and 125 for CPU GNN. A tiny direct model is a serious competitor. | — |
| [Blin et al., Batched First-Order Methods](https://arxiv.org/pdf/2601.21990) | Preprint 2026 | Parallel LPs for full SB on GPU | Figure 2 reports 12–489× speedup of the full SB computation versus 8-thread CPU. Revisit exact batched lookahead if deploying on GPU. This is a kernel comparison. | — |
| [Parker et al., CostStart](https://arxiv.org/pdf/2610.20892) | Preprint 2026 | Learned simplex warm starts across 25 LP classes | Iteration savings exceed time savings. Measure end-to-end cost against an installed parent basis. | [Generator](https://github.com/flixpar/SyntheticLPs.jl) |
| [Qian et al., Exploring the Power of GNNs in Solving Linear Optimization Problems](https://proceedings.mlr.press/v238/qian24a/qian24a.pdf) | AISTATS 2024 | Message passing approximates interior-point updates on LPs | Studies objective and constraint errors. Predicting an LP state offers no automatic certificate or advantage over warm simplex. | [Authors](https://github.com/chendiqian/IPM_MPNN) |
| [Tanneau & Van Hentenryck, Dual Lagrangian Learning](https://arxiv.org/pdf/2402.03086) and [Klamkin et al., Dual Interior Point Optimization Learning](https://arxiv.org/pdf/2402.02596) | Preprints 2024–25 | Learn dual solutions and restore feasibility on parametric optimisation problems | Table 1 of the latter compares dual gaps on four DC power-flow grids. Sub-percent gaps can still consume an entire branch increment here. | — |
| [Kılınç et al., strong branching inequalities](https://doi.org/10.1007/s10589-014-9690-8) | Comput. Optim. Appl. 2014 | Derive inequalities from strong branching in convex MINLP | Publisher abstract only. Reusing discarded probes for valid cuts already has precedent. | — |
| [Roland et al., A Hierarchy of Polyhedral Outer Approximations](https://arxiv.org/pdf/2510.11497) | Preprint v2, 2026 | Uses B&B trees to derive polyhedral bounds | Single-split objective inequality before Remark 3 and deeper generalisations. The inequality itself is established. | — |

A potentially distinctive contribution is to show that the **same action-conditioned state** predicts useful responses to unobserved follow-up interventions and supports a second proof query on a best-bound solver, within measured CPU limits. This is a research hypothesis. Neither a priority claim nor a generic claim that dynamics is necessary follows from the survey.

## Proposed world model and controller

Keep the graph encoder, A-3 shortlist and exact optimisation engine. At decision time encode the parent once using its cached context, **parent** LP features, active bounds, and a compact action description. Run a shared transition on (candidate, direction) for six children together. Give it a sparse view of affected rows and a pooled global response. Compare a cheap analytical estimate plus residual with a head using the same features directly. Account for basis queries, tensor creation and data movement.

### What the basis gives us for free, and what it costs to use

For the pure covering relaxation write M = [A, −I], with activity variables bounded below by 1. Partition M into basic B and nonbasic N. Write nonbasic movements as S t with t ≥ 0, where diagonal S is +1 at lower bounds and −1 at upper bounds. Remove fixed columns. With the original basis,

    Δx_B = −B⁻¹ N S t,       Δobjective = qᵀt,
    q = S(c_N − NᵀB⁻ᵀc_B) ≥ 0.

Fixing a fractional basic xⱼ to d leaves the parent primal infeasible and the reduced-cost signs initially available for dual simplex. The basis cannot remain the optimal primal solution. If j is basic at position r, define a = −eᵣᵀB⁻¹ N S and δ = d − xⱼ. The **one-row relaxation** minimises qᵀt with a t = δ and 0 ≤ t ≤ nonbasic widths. Use helpful signs in increasing qᵢ/|aᵢ| order. Because all other basic bounds were dropped, its optimum is a lower estimate of the true increment in exact arithmetic. If the reconstructed basic vector satisfies the dropped bounds, the estimate is exact. Otherwise degenerate pivots, substitutions and multiple other bounds may matter.

[Current implementation](../../bnb_wm/solver/neural_bnb.py#L827) already computes that relaxation with a dense factorisation. The easy shallow pilot found weak standalone ranking. The open opportunity is the **error left by the relaxation**. In a small training-only sample reconstruct the relaxed displacement, solve B Δx_B = −N S t, and measure how many other basic bounds it violates, by how much and on which rows. Compare cheap candidate features alone, the row estimate, a direct scorer with violation summaries, and a learned latent transition that updates those rows and predicts residual gain. A second intervention must operate on the updated state. Do not feed the true post-pivot basis.

Three diagnostics before fitting are particularly useful.

1. How often is the one-row displacement already feasible, yet implementation error produces a nonzero residual? Check signs, statuses, tolerances and different optimal bases before learning.
2. Does the residual change the winner among three, and can simple violation summaries account for it? If a deterministic correction works, retain it as a control. A nonzero violation alone does not prove a positive residual because another optimal displacement may exist.
3. Can we extract three rows and six displacement summaries within budget? Profile queries against the solver's existing factorisation, including Python conversions and any refactorisation. A fresh dense factorisation at each node is unlikely to fit. If too slow, use the tableau only as training supervision and distil the response into a cheap state update.

This is a structural diagnostic for the proposed second experiment. No altered solver state, unverified numerical ratio or failure sentinel should enter pruning.

**Predicted state.** For each child produce a latent residual, dual-price changes on rows, directional gain, and candidate activity probabilities for a subsequent action. Apply bound changes deterministically. Supervise gains in log space with an explicit zero mask and within-node product ranking. Use true child LPs only for labels. If top-k log files lack basis, feature tensors or child states, recollect on training-only trajectories. The present audit data are evaluation data. Do not fit on them.

**Structural loss.** In the pure Set Cover relaxation let ℓ and u be the child box bounds. For a proposed nonnegative vector y over covering rows, set r = c − Aᵀy. Then

    D(y) = 1ᵀy + Σᵢ min(rᵢ ℓᵢ, rᵢ uᵢ) ≤ cᵀx

for every feasible x, since yᵀAx ≥ yᵀ1 and the sum minimises rᵀx over the box. The parent's optimal dual has rⱼ=0 for an interior fractional column, so merely changing the box with that same y produces zero lift. Train a real response by maximising child D or minimising shortfall relative to the solved child. Reward equivalent dual optima equally. Measure recovered **increment** above v, including how often D fails to improve v at all. Compare parent reuse, cheap analytical dual adjustment and direct sibling gain regression. Extra rows require their own correct treatment or an explicitly weaker relaxation.

**Controller.** Use predicted product as the default. For an apparent close contest, query the same transition again on one plausible next variable per sibling, selected using only predicted activity and known fixings. Predict both grandchildren. A concrete rollout score is the product across the two children of the predicted weaker grandchild's gain over the original parent. Compare with the direct product and a matched direct two-action predictor using the same proposed actions. Test candidate feasibility, directional gain error and ranking on *held-out action sequences*. Score invalid second choices as failed proposals with fallback to the one-step rule. The old shallow two-step product null makes this a conditional experiment. No real child, true fractional mask or fresh child encoder may leak into selection. If only the one-step score wins, report improved imitation.

**Safety.** Neural scores only affect search order and ranking. The exact solver checks LP status, feasibility, pruning and proof. To actually tighten the bound from a model-generated dual, separately verify both sides with conservative arithmetic including rounding error, e.g. interval lower endpoints, and apply only to that local domain. Keep the parent's existing valid bound. Never use clipped training gains, floating-point approximate primal values, predicted infeasibility or raw model outputs as proof. A timed-out probe is unresolved. The proposed first experiment installs no cuts.

## Recommended experiments in order

These are proposed thresholds for development. Freeze them before collecting results. None of the three tests has run.

### 1. Measure the value of the intervention on A-3 trees

- Reserve four unused medium development seeds after checking hashes across training and prior panels. Start looking at 750110. Keep the 760000+ reserve untouched. Freeze the solver version, start incumbent and root bound. One worker with all libraries at one thread, parent basis checked, randomised run order. Disable diving and cuts for isolation.
- Through depth 3 run identical v3. **At every eligible node deeper than 3**, compare A-3, exact product on its top three, exact product on its top five and random top-three. Log actual divergence and multiplicity. For a small replay check, do the probes but retain A-3's choice. Assert identical ordinary search, including iteration counts. Isolate probes, restore the true parent basis, and handle unresolved probes by falling back to A-3 for the node.
- Compare lower-bound closure at 1,000 nodes (primary), 250 and 500 nodes, and at equal ordinary LP iterations. Record total elapsed time including probes, and bound at 120 s on traces that cover it. Never extend a short trace by pretending its final bound is a later sample. Use a common per-instance reference for every arm. At observed probe rates three and five candidates add roughly 85 and 140 seconds respectively for 985 deep decisions. These are planning estimates.
- Development screen for each exact arm: mean improvement ≥0.5 percentage points at 1,000 nodes, positive on ≥3/4 instances, and positive mean at matched ordinary work. Prefer three if it passes and retains ≥75% of five's measured positive gain. Four instances are for selection only. Log the time that a hypothetical replacement would need to save. Exact probes may be too expensive even when the decisions are useful.
- If neither passes, **skip training on this target** and move to experiment 3. A miss rules out this narrow justification for imitating the teacher. It says little about a different disjunction.

### 2. Require an advantage from modelling the transition

Only after experiment 1 passes, first collect a small training-only sample of real child and grandchild LPs. Test whether a **real** second intervention improves on the one-step winner at matched ordinary work using the same shortlist, depth scope and product aggregation. Keep a paired random second-action control. Avoid selection bias by comparing the two predicted follow-ups against the same actions evaluated on true children. For an action fixed or integral in the real child, use the recorded fallback, never quietly discard it. If the exact second decision adds no value, do not train a long rollout to mimic it.

For the surviving query compare A-3, a direct scalar reranker, direct two-gain regression, a direct scorer of the action sequence, and the shared latent transition. Give all learned alternatives the same current information, data splits, tuning budget and comparable latency. Include a shuffled-action ablation and a transition trained from scratch. Shuffling only the order of two gains cannot change their product. Shuffle the **candidate to outcome mapping** within the node, and test direction on the next query separately.

Use held-out instances and non-teacher action sequences. Require recovery of at least half the measured exact improvement at fixed nodes and a reproducible gain over the strongest direct control on the secondary query. Charge the complete prediction pipeline. The [corrected A-3 budget](../../results/latent_corr/wm_budget_vs_A3.txt) estimates 0.74, 1.43 and 2.88 extra ms/node for a constant gain of 0.25, 0.5 and 1 point at 300 seconds. Growing gains allow about 0.72, 1.33 and 2.45 ms. If a 0.5-point oracle advantage is only half recovered, budget for **0.25**. Remeasure the actual curve. For selective use charge the gate everywhere and profile the subset where the model fires.

**Confirmation.** Freeze selection before a new panel. Pair by instance, average repeated model seeds within each instance, and report uncertainty over instances. Predeclare the superiority comparisons against A-3 and the strongest direct control at 300 seconds with multiplicity control. Require positive mean, ≥0.25 points over A-3 and adjusted p < 0.05 for both primary comparisons. Report matched work and nodes, time to proof on easy, 600-second hard results, feasible incumbent gap and primal integral. Compare with default SCIP in the same environment. Repeat with identical periodic LP diving for solver variants. A better incumbent from the dive cannot establish latent planning.

### 3. Change the available decisions if the single-variable teacher stalls

For two distinct unfixed columns i,j with fractional s = xᵢ* + xⱼ*, split on xᵢ+xⱼ ≤ floor(s) or xᵢ+xⱼ ≥ ceil(s). Every binary solution belongs to exactly one side. Both exclude the current fractional point. Select a small number of pairs sharing tight covering rows among A-3's shortlist, with random feasible pairs and equal-count single-variable controls. Include the embedding-free overlap heuristic. Handle empty pools and certified infeasibility explicitly. A pair can be infeasible even where single fractional columns cannot.

First solve these alternatives offline on sampled A-3 states, comparing equal probe counts, gain distributions, fraction of new winners, iteration cost and stability. Proceed only if adding pairs improves the best product by ≥10% in geometric mean over the matched expanded single-variable pool and wins on most instances. Then repeat experiment 1 with true local branch rows before learning anything. This requires inherited local constraints, correct basis dimensions and node features. The saved one-column probes cannot evaluate it. A dual response model could transfer by representing any action as a sparse row plus direction and RHS. Test on held-out pairs against a direct generalized-SB learner. Pair branching itself is established prior art.

## Decision for this research cycle

Run experiment 1 first. A **positive proof-progress result** pays for testing whether a latent state earns its cost on a second query. A **negative result** redirects the world-model work to broader interventions. Defer more embedding reconstruction, self-trajectory completion labels, generic actor-critic training, frontier counts, cheap-tie selection and dense root cut ranking. The previous tests provide no reason to expect those changes alone to create a decision advantage. Periodic LP diving can proceed as a separate solver benchmark with the timed machine to itself. No training, architecture change, solver change or report edit is part of this review.
