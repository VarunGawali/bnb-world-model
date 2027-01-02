# Predicting when a branch improves on A-3

31 December 2026 · Literature review and derivations after Stage 3B

## Questions

1. What do the reported errors establish about global LP response?
2. Which objective prices a harmful override correctly?
3. Can earlier LPs supply information about a hypothetical child before branching?
4. What would distinguish useful dynamics from a better ranking loss?

## Summary

- Keep Stage 3C on hold. At five reporting instances these are development observations. The ranking diagnostic reveals a specific target mismatch, without establishing a hard feature ceiling.
- Treat staying with A-3 as an action worth zero. Both alternatives already have observed signed advantages. Learn their magnitudes relative to A-3, retaining sibling supervision.
- Use differences in LP prices to represent how far alternative global reoptimisations could move the two child bounds. A finite historical set may give exactly zero signal. The condition is derived below.
- Separate the contribution of a new objective, new inputs and a learned transition. Neither better calibration nor a successful override policy by itself demonstrates useful dynamics.

## Primary research and transfer limits

| Source | Evidence and comparator | Lesson for CutWorld |
|---|---|---|
| [Mandi, Bucarey, Mulamba & Guns, ICML 2022](https://proceedings.mlr.press/v162/mandi22a/mandi22a.pdf) · [code](https://github.com/JayMan91/ltr-predopt) | Compares pointwise, pairwise and listwise decision losses. Pairwise difference generalised best in their scheduling and matching experiments. | The closest loss design. We already know all three outcomes, so we can evaluate all differences without solving during training. Their results give no B&B guarantee. |
| [Elmachtoub & Grigas, Management Science 2022](https://arxiv.org/pdf/1710.08005) | Smart Predict-then-Optimize compares decision-aware surrogates with prediction losses on shortest paths and portfolios. | Price an incorrect choice by the lost objective. Here enumeration over three teacher scores is easy. The teacher itself is still a proxy for solver performance. |
| [Wang et al., ICML 2016](https://arxiv.org/pdf/1511.06581) | Dueling networks separate state value from action advantages, compared with single-stream Q networks on Atari. | Shared offsets cancel in ranking. An explicit reference action is available here. Temporal-difference learning is unnecessary for one-step labels. |
| [Farahmand, Barreto & Nikovski, AISTATS 2017](https://proceedings.mlr.press/v54/farahmand17a/farahmand17a.pdf) | Value-aware model learning analyses transition error through value functions rather than likelihood alone, with theoretical examples. | Train the response through queries that distinguish actions. An exact child product is a local query, outside their discounted-control guarantee. |
| [Mozannar & Sontag, ICML 2020](https://arxiv.org/pdf/2006.01862) | Cost-sensitive learning to defer compares joint decisions and confidence baselines on image and text tasks including CIFAR. | The reference can be wrong too. Learn relative utility. Here costs are continuous and we observe each candidate's outcome. |
| [Zarpellon et al., AAAI 2021](https://arxiv.org/pdf/2002.05120) | Compares branching policies using search-tree state on heterogeneous MILPs with branching baselines. | Context can help branching. Broadcasting more shared statistics alone need not identify which candidate benefits. |
| [Strang et al., PlanB&B, preprint](https://arxiv.org/pdf/2511.09219) | Learned B&B dynamics and tree search against imitation and RL on four MILP benchmarks including Set Cover. | Prior art for imagined child states. CutWorld's own Stage 2C makes deeper search under the tested objective a low priority. |

## Read the diagnostic carefully

The [report](../../results/stage3/rank_diagnostic.txt) and [implementation](../../tools/stage3_rank_diagnostic.py#L33) give G a gain of 0.0877 where A-3 missed SB3 and damage of 0.0735 where A-3 won, both averaged over **all** nodes. Net gain is 0.0142 in log-product units. Three distinctions matter.

1. **Clairvoyant selection.** Let Δ be the true log product of G's pick minus A-3's. The reported 0.0877/0.1815 ≈ 48.3% is the recovery if we switch to G whenever A-3 loses, even if G loses by more. Perfect selection between the two achieves E[max(Δ,0)], at least 0.0877 in these aggregates. Its exact value is unavailable from that table. Neither rule is deployable. Merely guessing whether A-3 is wrong misses both the alternative and the stakes.
2. **Error attribution.** The [component statistic](../../tools/stage3_rank_diagnostic.py#L81) allocates centred total squared error by E[e_k Σe]/E[(Σe)²]. Other rows and reduced costs sum to 67.3% of this allocation. Covariance matters. This is neither a causal fraction of ranking regret nor the improvement from fixing two labels. Their negative centred R² makes them plausible targets. Their errors can cancel between siblings or reverse after taking logs.
3. **A calibration clue.** G has centred RMSE 0.185, target spread 0.132 and correlation 0.362. Using these rounded averages as pooled moments only, the implied prediction spread is about 0.186 and the least-squares scale about 0.26. This follows from MSE = σp² + σt² − 2ρσpσt and scale = ρσt/σp. Per-instance averages do not determine exact pooled values. Any common positive rescaling preserves every argmax. Smaller errors alone cannot rescue the policy. Low training recovery at a selection-chosen epoch also cannot prove the inputs are insufficient.

## The decision target

Let L_j be the exact capped, floored log product for valid candidates and a the A-3 choice. Define Δ_j = L_j − L_a and Δ_a = 0. Each sampled parent provides all these labels. On this fixed set of parents,

    log-product regret(A-3) − log-product regret(j) = Δ_j.

A risk-neutral one-step controller maximises E[Δ_j | parent information], including zero. Example: an alternative gaining 0.02 with probability 0.8 and losing 0.20 otherwise has expected advantage −0.024. Even a reliable win classifier can make the wrong decision.

[Stage 3B](../../tools/stage3_train.py#L179) weights winner cross-entropy by a parent-level weight and adds pointwise regression. On a given parent, swapping the predicted scores of the two losing candidates leaves that cross-entropy unchanged even if one error is much more expensive. This is the specific gap a comparative loss fills.

**Recommended objective if training is later authorised.** Keep the same paired action-conditioned transition and the exact scoring convention. Compute predicted L from the two positive responses. Fit the mean squared error of the two signed differences relative to A-3, masking invalid candidates. Keep the existing directional and structured supervision as auxiliary losses. Tie-break toward A-3. Predicting differences in log product directly avoids treating log of expected gain as expected log gain. Use the exact solver floor and cap for labels. The theorem concerns the conditional mean for squared loss with unrestricted capacity, without auxiliary constraints.

There is no need to try a family of pairwise losses. For K valid actions with score errors e, Σ_{i<j}(e_i−e_j)² = K Σ_i(e_i−mean(e))². All-pairs squared difference and centred regression are equivalent up to scale. For three actions, A-3-relative squared error weights two contrasts and omits the challenger-to-challenger term. If each relative error is ≤η, the chosen action loses at most 2η to SB3 and at most η to staying with A-3. This follows by comparing the estimated maximiser with the true maximiser and the exact zero option. No measured uniform η exists.

**Rule for switching.** With calibrated expected advantages, retain A-3 if neither alternative is positive. A conservative margin τ > 0 may trade coverage for lower damage. Choose it only on selection instances, after maximising across alternatives, using realised signed gain per parent including zeros on abstentions. Never set τ on the five reporting instances. If every candidate was already scored, abstention saves no inference time. A pre-inference gate needs separate cheap features. Milliseconds and local log gain cannot be subtracted without a validated conversion.

## An action-specific global LP feature from earlier prices

On the [collected family](stage3a-plan.md), two-hop row totals reduce to global minus own-row totals. Conditional on those quantities they add no information about **where** distant prices could move. The [odd-cycle example](branch-response-theory.md) motivates a global query. The following derivation extends the [earlier dual bound](counterfactual-branching.md).

For min cᵀx, Ax ≥ b and parent box [l,u], take any nonnegative row prices y. Set r = c−Aᵀy, D(y) = bᵀy + Σ_i min(l_i r_i,u_i r_i) and δ(y)=v−D(y)≥0, with v the parent optimum. For a fractional binary j its unfixed box is [0,1]. Fixing to 1 replaces min(0,r_j) by r_j. Fixing to 0 replaces it by zero. By strong duality on finite feasible children,

    gain(j,1) = max_{y≥0} [ max(r_j(y),0)  − δ(y) ]
    gain(j,0) = max_{y≥0} [ max(−r_j(y),0) − δ(y) ].

These are raw improvements. A candidate's two responses come from the same global price landscape queried with opposite signs. At the optimal parent dual both expressions are zero. A different price vector helps only if its signed reduced-cost benefit exceeds its parent dual shortfall. This is an exact test for a useful price vector, independent of a network.

**Low-cost approximation, still unvalidated.** For each parent take a small fixed set of earlier ordinary LP price vectors on the same instance and row system, plus the current dual. Evaluate the two maxima restricted to that set, clipping below at zero. Compute δ once per stored vector across all three candidates. For binary pure covering one can cache D at the root box and adjust only the contributions of currently fixed columns. Verify sign conventions and row identity. Stored float32 reduced costs are approximate. Never use this feature to certify a bound. The [collector](../../tools/stage3_collect.py#L16) stored the required parent prices, reduced costs and packed bounds. Use only rows earlier in actual processing order. Exclude speculative solves, future rows and other instances. Use zero fallback without history.

**Failure condition.** If both maxima stay zero or coincide across candidates the feature cannot separate them. Dual vectors good for earlier nodes can have large shortfalls at the current box. Do not build a new transition around this feature without evidence it varies. The formula needs no new child LPs. No feature replay was run here.

## Decision

1. First priority if a saved-data analysis is authorised: on selection instances only, compute the signed improvement versus coverage of the existing frozen G after sorting by predicted advantage over A-3. Compare with a random subset of its switches at equal coverage. Under random thinning the expected net gain scales linearly with the retained fraction. This separates useful selectivity from fewer switches.
2. If further modelling is justified, compare a direct paired-gain head and G with the **same** relative objective, information and override rule. Give both any new global feature. Preserve the held-out query. Gains shared by both belong to the objective or inputs. G needs incremental decision value and useful successor prediction to support attribution.
3. Keep Stage 3C and new solver work on hold. The existing five reporting instances are exploratory for this redesign. Use fresh instances for confirmation. Equal-time progress with the same diving remains the practical endpoint. Exact LP decisions continue to govern all pruning and certification.

No training, new numerical diagnostics, collection or solver runs were performed. This review uses existing aggregates and analytical examples.
