# What to predict for imagined diving

23 December 2026 · Design review for binary Set Cover at `cdf5f0f` · [Evidence and calculations](fallback-evidence-2026-12-23.md) · [Branching companion](hybrid-branching-and-selective-inference.md)

## Questions

1. Which consequence should be learned when only one child is followed?
2. How much can a cheap deterministic repair do before we pay for a model?
3. How can we isolate the contribution of imagination from fewer LP calls or better repair?
4. Which labels exist now, which require new collection, and when should we abandon the approach?

## Summary

- Treat imagined diving as a **primal heuristic** that can be assessed independently of the branching gate. The incumbent is its only communication back to exact search.
- For the first study, **predict the improvement from a directed fixing followed by a specified repair**. Compare both directions and stopping. SB product ranks variables, and its two factors measure lower-bound changes.
- The saved pilot shows a meaningful gap between the objectives. Choosing the lower-bound child produced the cheaper repaired cover in 58 of 103 sibling pairs. On easy, always fixing up chose the cheaper cover in 57 of 89 pairs, compared with 52 of 89 for the lower-bound rule.
- Real LP reoptimization is a useful reference. A matched, infrequently refreshed dive with exact coverage updates and no learned dynamics is the crucial control. SCIP already supports infrequent LP solves.
- Start with one short decision sequence at the root. Require improvement over a direct scorer using the same inputs, repair and time budget before claiming value from a world model.

## The practical objective

In the [classical solver](../../bnb_wm/solver/classical_bnb.py#L236-L253) and [neural solver](../../bnb_wm/solver/neural_bnb.py#L187-L211), the first LP already feeds a rounding-and-repair heuristic. On the 30 saved easy classical runs, all first trace points had a feasible incumbent. Relative to each final proved objective, the initial median gap was **8.43%** (quartiles 4.89% and 10.80%). This is an opportunity for improving a cover. Time to first feasibility is a poor primary measure when a quick feasible solution already exists.

For binary Set Cover with nonnegative costs, keep the fixed-one set, fixed-zero set, committed cost, uncovered rows and free columns exact. A completion exists if every uncovered row has a free covering column. Necessity follows from that row, and setting all free variables to one proves sufficiency. A nonempty set of completions need not include one better than the incumbent. Extra side constraints can invalidate this criterion.

The exact incremental state at any depth only requires updating rows incident to a fixed column. A zero-fixing that removes the last option for an uncovered row is rejected inside the dive. A one-fixing covers its incident rows. At a real LP anchor, the slack change before reoptimization is also known, as in the [graph note](graph-locality-and-cut-generation.md). Deeper in the sequence, track exact coverage and availability. Treat fractionality, the LP optimum and the basis as unknown until refreshed.

## Evidence from the existing paired children

I reconstructed paths and fixings for all 103 parents with both children expanded in the stored [product-SB pilot](../../results/sb_collect/). Each split uses the expert-selected variable. The two child LP vectors are saved observations. No new LP was solved. The [replay](fallback-evidence-2026-12-23.md#one-fixing-and-repair) uses the same completion rule for both directions.

1. Start from the specified LP vector rounded at 0.5. Apply all locks.
2. Add the free column covering the most currently uncovered rows per unit cost until covered. Delete redundant, unlocked columns in descending cost order. Verify every row and fixing.
3. The starting cost $B$ is the better of the recorded parent cutoff and stopping to run that repair on the parent. Compare reusing the parent LP vector after fixing with using the recorded reoptimized child vector. The existing [solver heuristic](../../bnb_wm/solver/neural_bnb.py#L560-L581) does not perform this deletion pass or enforce dive locks. It can return a globally feasible incumbent outside a particular branch. Our comparison requires locks for attribution.

| Descriptive measure | Easy, 89 pairs | Medium, 14 pairs |
|---|---:|---:|
| Parent repair alone beats the recorded cutoff | 63 | 11 |
| Lower child LP objective picks the cheaper child repair | 52 | 6 |
| Always fix to one picks the cheaper child repair | 57 | 6 |
| Best of two directions reusing parent LP beats B | 28 | 9 |
| Best of two real child repairs beats B | 48 | 8 |
| Real pair beats B **and** both parent-vector alternatives | 39 | 4 |
| Mean retained improvement vs B, both parent-vector repairs | 0.55% | 1.77% |
| Mean retained improvement vs B, both child-vector repairs | 1.38% | 1.21% |
| Mean retained improvement vs B, take lower LP bound child | 0.94% | 0.65% |
| Mean retained improvement vs B, always fix to one | 1.08% | 0.80% |

Retained improvement is $\max(0,1-C/B)$ with $C$ the cost of the indicated repair. The two-direction rows spend two repairs and reveal both outcomes. The lower-bound and always-one rows each take one repaired child, but the lower-bound rule also needs both LP objectives. None is a timed comparison. The medium result cautions against assuming more LP information automatically produces better greedy completions.

These are selected expert prefixes from 20 easy and 5 medium files, with repeated parents per instance, one split variable per parent, no pruned siblings and no alternative-action child vectors. The incumbent is the collector's recorded cutoff. A live solver can have a much better incumbent. These figures do not measure a learned policy, statistical significance, or expected solver speedup. They do suggest comparing **repair alone before training a dive model**. The policy of stopping can be valuable.

## Direct literature on MIP primal heuristics

Links are original papers and implementations. A dash indicates an unverified code release. Metrics differ between rows.

| Paper | What it does and measures | Implication for CutWorld | Code |
|---|---|---|---|
| Nair et al., [Solving Mixed Integer Programs Using Neural Networks](https://arxiv.org/pdf/2012.13349), arXiv 2020, v3 2021 | Neural Diving learns distributions over assignments from feasible solutions, fixes subsets, then solves residual sub-MIPs. §6 reports time to 1% mean primal gap 3× and 3.6× shorter than Gurobi on two datasets using parallel sub-MIP solves. | Include a one-shot partial assignment plus identical repair. Parallel sub-MIP solving has a different compute budget. | [Release](https://github.com/google-deepmind/deepmind-research/tree/master/neural_mip_solving) |
| Paulus & Krause, [Learning to Dive in Branch and Bound](https://arxiv.org/pdf/2301.09943), arXiv 2023 | L2Dive combines assignment confidence with complementary-slackness information from current LPs. Table 1, unnormalized Set Cover primal gap 55 vs 95 for vector-length diving, equal dive budget 100. Table 2 evaluates full solvers on load balancing and verification. | The closest direct sequential baseline. A prediction of an assignment and a rule to choose the next fixing are different jobs. The Set Cover numbers are in absolute objective units. | — |
| Yoon et al., [Threshold-aware Learning](https://arxiv.org/pdf/2308.00327), arXiv 2023 | Learn how much to fix in partial solutions. Table 2, one-second Set Cover gap 3.09% vs 3.13% for a confidence filter and 8.99% for Neural Diving. | Fixing fewer variables can preserve good completions. A simple confidence filter was close to the learned method in that setting. | — |
| Sonnerat et al., [Learning a Large Neighborhood Search Algorithm for MIPs](https://arxiv.org/pdf/2107.10201), arXiv 2021, v3 2022 | Improve incumbents by choosing variables to unfix and reoptimizing. Fig. 2b shows better final average primal gaps than Neural Diving alone on five datasets. Learned methods used parallel compute, SCIP a single core. | Keep the root incumbent and compare to a basic improvement heuristic. Only consider learned neighborhood search if the first dive saturates. | [Release](https://github.com/google-deepmind/neural_lns) |
| Khalil et al., IJCAI 2017, [Learning to Run Heuristics in Tree Search](https://www.ijcai.org/proceedings/2017/0092.pdf) | Predict when a heuristic will find an incumbent. Table 4 on MIPLIB reports a 6% primal integral improvement over default SCIP. | The probability of an improvement has to be considered together with its size and its cost. | — |
| Chmiela et al., [Learning to Schedule Heuristics in Branch-and-Bound](https://arxiv.org/pdf/2103.10294), arXiv 2021 | Learn heuristic order and budgets on generalized independent set problems. Tables 1–2 show primal integral improvements over default SCIP, including transfer to larger graphs. | A fixed, well-tuned budget is a serious comparator for a learned stopping rule. | [Release](https://github.com/antoniach/heuristic-scheduling) |
| He & Vitercik, ICML 2025, [Primal-Dual Neural Algorithmic Reasoning](https://arxiv.org/pdf/2505.24067) | Supervise intermediate algorithm steps and final outcomes. Table 1, Set Cover at size 1,024, weight relative to an approximation algorithm 0.913 vs 1.006 without traces. | Use covering structure explicitly. Their warm-start solver result is on vertex cover. Their Set Cover denominator is an algorithm’s output. | [Release](https://github.com/dransyhe/pdnar) |

**An important classical control.** [SCIP 9.2 diving code](https://github.com/scipopt/scip/blob/v920/src/scip/heuristics.c#L711-L740) re-solves after a specified number of fixings or sufficient domain changes and can backtrack on cutoff. “Avoiding one LP per fixing” is already available without learning. A defensible contribution would improve the next choice **between** refreshes under the same LP schedule and total time.

## Alternatives for the dynamics objective

| Primary research | Comparison and result | Transfer limit | Code |
|---|---|---|---|
| Grimm et al., NeurIPS 2020, [Value Equivalence](https://arxiv.org/pdf/2011.03506) | Restricted transition models matched on selected Bellman updates can outperform maximum likelihood for planning in Four Rooms, Catch and Cart-Pole (Figs. 3–4). | A repair-value reader defines a useful probe. Agreement does not prove Markov sufficiency or full value equivalence. | — |
| Strang et al., [PlanB&B](https://arxiv.org/pdf/2511.09219), arXiv v4, 2026 | In the auction ablation (Fig. 7), node branchability was important for search while consistency had little final effect. | Two-child work differs from a one-path primal return. Keep task-specific outcomes. | [Release](https://github.com/abfariah/planbb) |
| Ye et al., NeurIPS 2021, [EfficientZero](https://arxiv.org/pdf/2111.00210) | Align predicted and observed projected states. Table 8, Breakout score 388.8 full vs 12.0 without consistency. | Contrast with PlanB&B. Retain alignment as a controlled auxiliary and measure useful decisions separately. | [Release](https://github.com/YeWR/EfficientZero) |
| Janner et al., NeurIPS 2019, [When to Trust Your Model](https://arxiv.org/pdf/1906.08253) | In the Hopper ablation, one-step model data retained much of the benefit, and 200-step rollouts performed worse for policy learning. | Short model sequences from real anchors are a hypothesis for dives. This result concerns training in continuous control. | [Release](https://github.com/jannerm/mbpo) |
| Hansen, Wang & Su, ICML 2022, [TD-MPC](https://proceedings.mlr.press/v162/hansen22a.html) | Combine reward, temporal-difference and latent consistency targets with short planning and terminal values. Fig. 11 shows inference time growing with budget. | A fixed repair can supply a measured terminal outcome, avoiding an unvalidated long-horizon value bootstrap. | [Release](https://github.com/nicklashansen/tdmpc) |
| Hafner et al., ICLR 2020, [Dreamer](https://arxiv.org/pdf/1912.01603) | Latent imagination with a learned value beyond the horizon was more robust to horizon choice than the no-value ablation on visual control (Fig. 4). | Defer λ-returns until a completion-value reader works on real states. Discrete fixings and certified LP checks are outside this experiment. | [Release](https://github.com/danijar/dreamer) |
| Buckman et al., NeurIPS 2018, [STEVE](https://arxiv.org/pdf/1807.01675) | Weight rollout targets by ensemble uncertainty. Fig. 3 compares sample efficiency with model-free and model-based baselines on continuous-control tasks. | A later adaptive refresh could use calibrated uncertainty. Ensembles add cost and dispersion need not capture shared bias. | [Archive](https://github.com/tensorflow/models/tree/archive/research/steve) |
| Ross, Gordon & Bagnell, AISTATS 2011, [DAgger](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) | Aggregate supervision on learner-visited states. Interactive imitation outperformed ordinary supervised learning in sequential control experiments (Figs. 2 and 4). | Collect actual dive states if a pilot works. Repeated expert B&B prefixes cannot identify outcomes of unseen fixes. | — |
| Wang, Wang & Pajarinen, [Learning Multi-Timescale Abstractions](https://arxiv.org/pdf/2605.17058), arXiv 2026 | Latent planning in adaptive influence maximization and stochastic orienteering. Table 3b reports 31.60 vs 15.89 reward for full vs reactive model-free variant on the latter. | Adjacent evidence for planning over blocks of decisions. Neither problem is MILP diving. | — |

## A target for one directed fixing

The [current trainer](../../bnb_wm/training/trainer.py#L580-L635) fits latent and variable transitions, multi-step rollouts, absolute bounds and dual improvements. These losses can reward learning progress shared by every action at a node. Even a perfect predictor of both lower bounds would lack the cost of the particular feasible solution that repair will find. A product SB label also discards which direction achieved which gain.

Keep the transition objective as a control. Choose an additional objective according to the decision.

| Use | Predict | First check |
|---|---|---|
| Auxiliary training for branching | Distribution over the next fractional variable at an actual expanded child, using that child's product-SB targets | [Next-choice comparison](algorithmic-reasoning-child-decisions.md) with the same candidate mask on parent, imagined and real embeddings. It says little about choosing a dive direction. |
| Choosing a branch for proof | Work under **both** children for a fixed continuation, accounting for censored subtrees | [Real-child test](tree-value-backups.md) against a direct parent-action predictor. Keep separate from primal quality. |
| Finding a better cover | Expected retained improvement after one **directed** fixing and a specified continuation | Compare to stopping, to both directions under cheap repair, and to a direct predictor. This is the recommended new target for diving. |

At a parent $s$, let $U$ be the cost of a verified incumbent and $R$ a fixed, deterministic, lock-respecting repair with a specified input vector. Compute the stopping baseline $B=\min(U,C_R(s))$ once. Require finite positive $B$ on this family. Keep it fixed while comparing all actions. For $a=(j,b)$, perform that fixing then at most $H-1$ more fixings under a frozen continuation rule $\pi$. Record the verified cost $C^{\pi}_{R,H}(s,a)$ at the end under a declared LP schedule and time cap.

$$
u(s,a)=\max\left(0,\frac{B-C^{\pi}_{R,H}(s,a)}{B}\right),\qquad u(s,\mathrm{stop})=0 .
$$

If the deployed procedure delivers no improvement before its deadline, it keeps $B$. Store the reason separately, including timeout, infeasibility or failed repair. A missing counterfactual in a historical file is **unknown**. Never fill it with zero. If testing a tree node, the incumbent may come from another node. It remains a valid global fallback.

Start with squared error on this bounded target, which estimates conditional **mean** improvement. Normalize within each parent and average parents within instance before averaging instances. Each parent contributes

$$
L_{\rm dive}(s)=\frac{1}{|A_s|}\sum_{a\in A_s}
\left(q_\theta(s,a)-u(s,a)\right)^2 .
$$

A pairwise win label gives a tiny win the same importance as a large one. A probability of success alone ignores the size of the saving. Measure decision regret $\max_{a\in A_s\cup\{\mathrm{stop}\}}u(s,a)-u(s,\hat a)$, including all-zero parents, and also report how often **any** improvement existed. On validation instances choose a minimum predicted improvement to justify another call, accounting for its measured time. With zero threshold and strictly positive predictions the model would never stop.

**Why this objective can matter even when latent error falls.** Let $Q$ be the true conditional mean improvement under the fixed continuation and $q$ the fitted score. If $a^*$ maximizes $Q$ and $\hat a$ maximizes $q$ over the same finite set including stop, then

$$
Q(a^*)-Q(\hat a) \le 2\max_a |q(a)-Q(a)|.
$$

Insert the two predicted scores and use $q(a^*) \le q(\hat a)$. The bound explains the relevance of candidate-level error. Mean training loss alone does not guarantee small worst-action error. A low latent reconstruction error supplies no comparable guarantee without assumptions on the reader and its calibration. The bound covers one decision under the specified continuation. A changed continuation or time budget requires new evidence.

### What would actually identify a dynamics contribution?

1. **Collect a small matched sample first.** The [collector](../../tools/collect_sb_product.py#L108-L160) stores both gains per candidate, but child vectors only for subsequently expanded nodes of the chosen split. On separate training instances take two different variables from a predeclared cheap shortlist and label both directions of each plus stopping. Record actions that close immediately. Use the same continuation, endpoint repair and budget for each alternative. Split by instance before constructing labels. Sample paths the dive actually visits if the pilot succeeds.
2. **Test the information before retraining.** Freeze v3. Train a small reader on real child representations to predict the observed utility. Evaluate that same reader on the real child, the imagined child, a copy of the parent and an imagined child with the input direction swapped. Keep the requested locks and action metadata correct during the swap. Supply all readers with the same exact residual coverage, committed cost and remaining budget. Train a comparably sized direct parent-plus-action reader separately. Only the real-child diagnostic sees future LP features. Evaluate the direct and imagined readers on the same parents. A real reader may detect an outcome that is impossible to forecast cheaply.
3. **Change one loss only if justified.** If the real reader helps and the imagined reader falls short, use $L_{\rm dyn}+\lambda L_{\rm dive}$ during dynamics fitting, with the reader on predicted child states and encoder initially frozen. Compare against $\lambda=0$ plus a fitted probe with the same data. Continue to check state error vs copying and branch-policy quality. Jobs 014/015 compare the existing dynamics training signal. Their comparison cannot establish the value of this new outcome or of online imagination.
4. **Match labels to deployment.** For $H=1$ the pilot uses a real child LP vector. Predicting its repair cost does not produce that vector. With no LP refresh and the same parent vector, one can directly try every shortlisted repair if affordable. At this horizon a successful learned choice demonstrates action scoring. To test sequential imagination, take a short block, e.g. four fixings with a common final LP refresh and repair. Collect matching four-step labels using a fixed cheap continuation first, then validate the deployed policy end to end. If the endpoint LP is removed, regenerate labels with the actual stale-vector repair. Never credit an imagined path with a cover from an uncharged real LP.

## Smallest defensible solver study

Start with a single bounded root dive, then resume the **same** classical search. An example cheap continuation fixes the free column with greatest uncovered rows per unit cost to one, breaking ties by index. When there are no uncovered rows, stop. For the learned comparison keep a common deterministic candidate generator from the last anchor and current free set. Do not assume a stale fractional value is the reoptimized solution. Batch directed actions and include that work in the clock.

| Comparison | What it identifies |
|---|---|
| Existing root incumbent vs stopping repair with deletion vs repeated cheap repairs within the same budget | Headroom over deterministic completion and spending more time on the incumbent |
| Real LP after every fixing vs every fourth fixing, with the same cheap rule using LP features | Effect of skipping LPs. A simple LP-dependent rule picks the most fractional free column at the last anchor and rounds to nearest, trying the other direction if blocked. |
| One-shot partial assignment vs direct sequential scorer vs dynamics, all with the same endpoint refresh and repair | Value of sequential decisions and of the learned transition beyond direct action scoring |
| Dynamics vs copied latent with identical exact updates, followed by the same reader | Whether learned state changes carry useful information beyond the exact combinatorial updates |

First compare on matched prefixes and fixed LP budgets. Then allow **each** competitor to spend the same total wall time, including all LPs, encoding, inference, repair and feasibility checks. Count actual refreshes. If a dive fails, discard its temporary bounds and continue. Recheck every proposed cover against the original constraints, integrality and objective before passing an incumbent to search. No prediction can certify an LP bound, infeasibility or pruning.

For fixed total time $T$, predeclare a common positive reference cost $z_{\rm ref}$ per instance. After the shared root incumbent, track $g(t)=(U(t)-z_{\rm ref})/z_{\rm ref}$ and report $T^{-1}\int_0^T g(t)\,dt$ over the common post-root window. Use proved optima where available and label best-known comparisons explicitly. Keep reference costs out of prediction and fixing decisions. Report end gap, time to **first improvement** with failures censored, total solve time including root work, certified gap and proof rate. Pair by instance and bootstrap instances, keeping all decisions on an instance together.

**Decision rule.** If cheap repair wins on time, use it. If a direct scorer ties the dynamics model in quality at lower cost, use the direct scorer. Advance imagined diving only if it improves the held-out primal integral over both under equal time without an unacceptable proof-time penalty. A training-only benefit from dynamics remains a separate, testable result.
