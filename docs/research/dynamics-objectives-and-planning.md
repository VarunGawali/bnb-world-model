# CutWorld | Teaching a latent transition to make a better branch decision

30 December 2026 · Research note and retrospective audit · No training or solver changes

1. Which consequences of a hypothetical fixing should survive compression?
2. What does the fixed-node gain in Stage 1 license us to optimise?
3. How much of the next decision is lost by carrying forward the parent's candidates?
4. How should a controller combine two children under best-bound search?
5. What would distinguish reusable dynamics from direct score prediction?

## Summary

- Start with **six directional child LP improvements**, grouped as three sibling pairs at the same A-3 node. Use product regret to weight errors. This is the one short-horizon teacher with positive evidence on the current search.
- A product alone cannot identify a transition. Also predict **which variables become good next decisions in each child**, including variables outside the original shortlist. An exact rerank of inherited choices misses much of the opportunity.
- The cheapest test of a useful latent state is to ask it to predict the outcome of **a second, specified fixing**. Learn the change from that fixing's standalone effect. An additive baseline is already quite strong.
- Keep the first deployment score simple. Test deeper planning with real children before assigning a learning objective to that planner. An accurate answer to a useless question still wastes compute.
- The final criterion is higher certified bound at equal time than A-3 and a matched direct predictor. No result here demonstrates that yet.

## 1. What changed since the previous review

[Stage 1 results](../../results/latent_corr/stage1_medium_analysis.txt) and [protocol](../../results/latent_corr/stage1_preregistration.md) now exist. On four new medium development instances, A-3 with exact product strong branching (SB) on its first three candidates below depth 3 gained **0.732 percentage points of initial gap closure at 1,000 nodes**, 0.621 at matched ordinary LP iterations and 0.966 at 2,000 nodes. All four improved. Random top-three lost 0.520 at 1,000. Exact top-five gained 0.766, so three retained about 96% of the observed mean five-way gain at this checkpoint. This differs from the earlier 76% figure for **offline teacher regret**. At 2,000 nodes A-3 took 31.9 s and exact top-three 184.3 s including probes. This is development headroom, with no equal-time win.

The [previous review](counterfactual-branching.md) derived the tableau relaxation, dual bound and verification economics. This note focuses on choosing supervision. The earlier shallow pilot, completion-cost diving failures, near-tie work result and failed latent attribution remain constraints. The medium LP-diving improvement is separate. The final test should give both branching systems identical diving schedules.

**Code audit.** [Base losses](../../bnb_wm/training/losses.py#L103) train latent similarity. [The trainer](../../bnb_wm/training/trainer.py#L515) already supports per-variable reconstruction, direction, optional heteroscedasticity, overshooting and bound grounding. [Soft policy training](../../bnb_wm/training/losses.py#L43) already offers within-node soft targets. [Stage B](../../tools/latent_corr_stageB.py#L255) trained multiple steps with policy KL and feature reconstruction using actual child observations. The missing supervision in these paths is a grouped comparison of hypothetical siblings **before** observing any reoptimised child, plus a probe of what that same state predicts under another action. Merely adding more KL, an absolute bound head or a rollout curriculum repeats existing capabilities.

## 2. New empirical evidence

[Reproduction script](../../tools/dynamics_target_audit.py) · [Complete output](dynamics-target-audit.txt) · [Collector](../../tools/neartie_screen.py#L62)

Run `python tools/dynamics_target_audit.py` from the project root. Uses the existing corrected parent-basis file `results/latent_corr/neartie_medium.jsonl` only. Ten medium development instances 750100–750109, 19,850 deep parents, 59,550 top-three candidate pairs. First average within each instance, then average the ten results. Output ranges are instance extrema. All analyses are retrospective. Sampling every twentieth eligible node and following the realised A-3 tree can bias the distribution. Nodes are correlated. No new confirmatory p-values.

### The loss should care about the size of a mistake

Write Pⱼ = gⱼ₀ gⱼ₁ for the product of the two positive LP gains. Let R = 1 − P(A-3)/max₃ P. This local denominator differs from full-candidate regret. The winner changes 53.5% of the time. Mean R is 0.1406.

| A-3 product loss | Fraction of nodes | Share of summed local loss |
|---|---:|---:|
| Above 10% | 42.5% | 96.1% |
| Above 20% | 31.6% | 84.5% |
| Above 30% | 20.9% | 65.6% |

These are hindsight opportunities. They suggest weighting training examples by consequences. They do not establish that an online gate can identify these states or that 84.5% of solver progress comes from them. Evaluate any gate using only parent features and a random gate at identical coverage.

### Direction matters even with a perfect product teacher

For 68.9% of the 59,550 pairs the larger gain exceeds twice the smaller. Up is larger 85.1% of the time. Replacing both gains by their geometric mean preserves **every** product decision but overstates the weaker gain by 109.8% on average (mean of individual relative errors). Swapping up and down also preserves every product. For example (0.1, 0.9), (0.3, 0.3) and (0.9, 0.1) all score 0.09. Their weak-child gains or direction differ. This is an identifiability problem even with perfect imitation. Test direction against an always-up baseline and measure continuous gain error separately.

### The strongest new lead is what happens to the next shortlist

Linked 19,690 realised child nodes by ID, depth, order and the [actual up/down child convention](../../bnb_wm/solver/neural_bnb.py#L1458). The measured parent-to-child objective difference matched its stored directional probe within 1e−5 for every link. Full SB labels and a processed sibling are available on 985 of those children (447 up, 538 down). At these children use regret 1 − best product in proposal / best product over all fractional variables. Give every pair the same **perfect** downstream reranker. An invalid proposal earns zero and consumes its slot.

| Source of two candidate slots | Mean full-child regret ↓ |
|---|---:|
| Parent A-3 ranks 2 and 3, after branching on rank 1 | 0.2313 |
| Parent rank 2 plus first distinct choice from true child A-3 | 0.1474 |
| Parent rank 2 plus first distinct choice from sibling A-3 | 0.2846 |
| True child's own A-3 first two | **0.1137** |
| Opposite sibling's A-3 first two | 0.3603 |

The remaining two parent choices both stay fractional in 99.3% of the sample, yet contain a full child SB winner in only 24.2%. Even the four remaining in the parental top five contain a winner in 42.0%. Among the two, choosing by old parent SB products gives 0.2847 regret. Perfect reranking lowers it to 0.2313. The mean per-instance ratio of these regrets is **81.3%**. That fraction of the stale rule's regret remains because the two available choices are limited. This decomposition uses hypothetical parent products, not A-3's observed policy loss.

The sibling penalty is +0.2466, positive on all ten instances (range +0.175 to +0.307). It remains +0.2294 on the 894 cases where both sibling proposals are valid, and is positive in both directions. The siblings share their first choice only 8.6% of the time. **This is evidence that a desirable successor query is direction-sensitive.** The true-child proposer gets a real LP, an unavailable oracle for a pre-action model. It does not follow that a network can predict it, or that better proposals change the original parent choice.

### How much really needs a second transition?

On 978 fully labelled children where both inherited actions remain fractional, their exact product ordering reverses in 27.0%. For the 3,926 surviving directional queries, write v for the parent optimum, a for the actual first fixing and b for a possible second fixing of a different variable.

    g(a) = v(a) − v
    I(a,b) = v(a,b) − v(a) − v(b) + v
           = g(b | a) − g(b)

The absolute error from simply reusing g(b) is **0.1003 objective units** versus a mean true second gain of 0.7104. In 6.9% of observed cases the old and new gain differ by more than a factor of two. The interaction is negative 51.6% and positive 48.4% of the time. Use a **signed** residual. It is distinct from the nonnegative residual above a valid one-row lower bound. This subset is highly selected for surviving strong parent actions. Newcomers could behave differently. The log has no joint outcomes for unchosen first branches.

For finite exact relaxations on the same local domain, fixing distinct binary coordinates commutes. Thus I(a,b)=I(b,a) and v(a,b)≥max(v(a),v(b)). The latter inequality passed for every observed query. A max-only estimate has 0.4243 mean absolute error here. Train a soft consistency check on joint **objective values** under identical bound sets, not on basis, dual vector, hidden state, incumbent history or solver cost. If branching order introduces different cuts or propagation, compare on a frozen LP. Equality does not require both action orders to be valid choices of a fractional branching policy. Use offline bound interventions for the missing order.

## 3. A training specification

### Parent-only contract

Freeze A-3 initially. Encode the parent cache, exact parent LP features and candidate identity, fixing direction, distance to the bound, cost, local bounds and sparse row context. If available cheaply, add reduced-cost and basis/tableau summaries to **all** controls. The solver knows these before branching. Pack three actions × two directions. Apply the fixing exactly. Keep a shared parent context plus a small action-conditioned child update. Each latent must be independently queryable by variable identity. For imagined proposals include a broader unfixed pool than the parent's original three. Profile all-variable scoring versus a fixed parent-only pool such as the top 16 plus a sparse neighbourhood. Report pool coverage first.

Forbidden inputs include the child LP, true child fractional mask, child logits, probe iterations, sibling observations and future incumbent. Use these only as training/evaluation labels. The old probe logs are development data. They lack all the data needed to fit the new model.

### Minimal loss for the first transition

For finite optimal children, use parent-relative gains. Choose a fixed positive scale s from training data, or a parent-only normaliser. For strictly positive gains define u_d=log(max(g_d, ε)/s), m=(u₁+u₀)/2 and a=(u₁−u₀)/2. Here a denotes signed imbalance. The product ranking uses 2m, while a identifies the direction. Recover the two logs as m±a. A separate mass-at-zero label handles genuine zero gains. Use the same numerical convention as the deployed SB comparator for product targets, with raw gains retained for diagnostics.

    L_gain = average Huber(û_d − u_d) over directions and candidates
    p_j = P_j / max_k P_k
    w_ij = |p_i − p_j|
    L_rank = mean over the three unordered pairs of
             w_ij softplus(−sign(p_i−p_j) (2m̂_i−2m̂_j)/T)
    L_first = L_gain + λ_rank L_rank

A common scale cancels within the node. A pairwise logistic term alone does not calibrate magnitudes. Use the unnormalised weights above, since normalising by each node's total weight would inflate near-ties. Report missed gains and losses introduced on parents where A-3 was already right. Compare with direct product, plain two-gain and soft policy scorers trained with equivalent information. The controller can initially maximise predicted product. This first task alone is genuine pre-action prediction but still leaves open whether representational dynamics helps.

**Analytical option.** Compute the one-row bound t from the [simplex derivation](counterfactual-branching.md). On valid rows parameterise the raw gain as t plus a nonnegative correction. Record any t>g beyond tolerance as an implementation diagnostic. Compare with unconstrained residual and raw gains on identical inputs. Include the cost of basis extraction. Use expensive tableau computation only for labels if it exceeds the budget. Dual movement is optional supervision via a feasible dual value, avoiding arbitrary optimal-basis targets.

### Make the predicted child reusable

For each child, let a query head score unfixed variables using imagined state and variable identity. Predict separate fractional eligibility and decision quality. Use exact child SB on a bounded proposal pool, plus random negatives and real high-scoring newcomers when collecting labels. Without all-candidate probes call it restricted-pool regret. Include true child A-3 proposals only as supervision or an oracle. A newcomer outside the deployed pool counts as a miss. There is no need to decode the entire child graph.

    L_next = masked eligibility BCE + regret-weighted ranking of child actions
    L_pair = Huber(Î(a,b) − I(a,b)) in training-scale units
    L_order = Huber(v̂(a,b) − v̂(b,a)) in the same units
    L = L_first + λ_next L_next + λ_pair L_pair + λ_order L_order

For L_pair run the same transition twice on a specified second fixing. Form Î from predicted joint and standalone values, with direct supervision on joint endpoint errors as a diagnostic. Avoid an unconstrained auxiliary head disconnected from the planner. Apply L_order only for equivalent verified domains, after L_pair. Symmetry alone admits a trivial additive model. Distil exact second gains on held-out combinations. Compare interaction error against zero interaction and against a direct model of the two-action tuple. Keep reconstruction at weight zero in the primary test, then add it back as an ablation.

Start with L_first, then add L_next, then L_pair. Do not enable all terms together. Fix training-set scales, start T=1 and try λ_rank in {0, 0.3, 1} on validation. Set the next active term to comparable initial gradient scale on a training-only batch, then freeze the coefficient. These are proposed defaults. Use the same search budget and multiple seeds for controls. Refit normalisation on every row that can enter a rollout. Label optimal, integral, certified infeasible, timeout and error separately. A timeout/error masks the affected target. An integral child can have a valid gain but no next branch. Never assign a closing reward to an unresolved probe.

## 4. Planning objective and a falsifiable sequence of tests

**One-step reference.** SB3 is the teacher supported by the pilot. Keep the product and opposite child effects separate. The controller chooses one variable, and the solver creates both children. A single best path is appropriate for diving but does not cover both proof obligations.

**Test two possible continuations before training them.**

1. Use the earlier two-step product control. In each child propose two follow-ups and pick one by its child SB product. For each original direction d, form h_d = g_d + min_e g(e | d, proposed variable). Rank first actions by h₀h₁. Compare against simple SB3. Use the same terminal convention across all arms, capping at the current incumbent for certified closure and treating unresolved labels as missing. The old shallow null makes this a deliberately tough test.
2. A controller tied more directly to proof is a **fixed improvement threshold**. At a parent choose a common target v+δ, for example the training median weaker gain and twice that amount, fixed ahead of evaluation. For each candidate count how many of the two child LP bounds remain below target. Expand those sides for one more split and count the surviving grandchildren. Charge an expansion for every child that requires it. With two immediate LP solves this gives a simple depth-limited cost 2 + number of expanded children + c × number of unresolved leaves. Use c=1 as a prespecified one-more-LP proxy and SB3 for ties. This estimates a truncated proof obligation, not total solver work. At a live best-bound node, other queued nodes can dominate the global minimum. Measure actual frontier progress and ordinary work, and never use predicted threshold crossings to prune.

**Why test a threshold?** The earlier one-step frontier count was constant because no nodes were pruned. Here a leaf counts if its bound is below a *common future target*, even if all leaves remain open. If the targets saturate on training data, the query carries no ranking information. A useful alternative for a sensitivity check is the [abstract tree growth rule](https://arxiv.org/pdf/1511.01818). For a repeatedly used pair of positive gains solve exp(−ρg₀)+exp(−ρg₁)=1 and minimise ρ. It selects a different candidate from product on 25.5% of logged triples. Product incurs only 2.7% mean relative excess in this **modelled rate**, against 10.5% for A-3. Identical repeated gains are a strong assumption. This is a control, not evidence of a better solver.

### Recommended next experiment, before neural training

**Stage 2A, data and analytical residual screen.** Use new training/development instance hashes, no existing audit or confirmation seeds. Start with 32 deep nodes spread across depths and times on each of four medium development trees. Branch on all three alternatives both ways using isolated parent bases, verify objective and candidate bookkeeping, and retain all six real children. At each, compare two inherited proposals, true child proposals, sibling proposals and one retained plus one new. Probe their union, include a random proposal and a random set of non-shortlisted first actions on a small subsample. For an unbiased full winner diagnostic, exhaustively probe every eighth sampled child selected independently of outcomes. Check the fraction of winning newcomers inside the parent-only deployment pool. Probe all second slots needed for the two real backups above. Six child LPs and four grandchildren per child give **30 LPs per parent for one two-slot arm**, before overlap savings, extra controls or exhaustive labels. At 12 ms per probe that's about 46 s of LP work for 128 parents in that one arm. Profile actual total time.

Log a parent ID and domain hash, shortlist, action, basis install status, unclipped objectives, raw features, analytical estimate, violation summaries, all successors, masks, statuses, LP work and wall time. Measure how often the one-row residual changes the winner, distributions of I for inherited versus new variables, plus first-decision changes across backups. A child-only improvement that leaves every parent winner unchanged has no control benefit.

**Stage 2B, real-children gate.** Run the best prespecified exact continuation against SB3 on separate instances at all eligible deep nodes. Compare fresh versus inherited proposal pools under the same backup, then a random or direction-swapped proposal with the same number of probes. Keep SB3, A-3, incumbent policy, search order and top-three shortlist identical wherever possible. Require positive mean closure at equal ordinary LP work and nodes, with a proposed exploratory minimum of +0.25 points over SB3 at 1,000 nodes on average and wins on at least 3/4 fresh development instances. Use a new panel for confirmation. Charge probes separately and also report actual elapsed time. If only the one-step teacher succeeds, train L_first and use L_next as a tested auxiliary hypothesis. Do not claim deeper planning. If both continuations fail, revisit the query or richer disjunctions before investing in long rollouts.

**Stage 2C, learning and attribution.** Only after training approval. Group labels by parent and split by instance. Use disjoint development and final test trees. Test held-out initial alternatives, directions and ordered action pairs. Measure transfer onto the learned controller's own states. Compare these alternatives with the same pre-action features and measured cost.

**Separate representation failure from decoder failure.** At evaluation only, feed the same query decoder three inputs for the same fixed query set. Use a freshly encoded true child, its predicted latent and a copied parent. For the fresh arm, project into the same latent space and ensure that the decoder was also calibrated on real states. Report full-child regret and joint gain error under all three, then repeat after swapping sibling latents while keeping query IDs fixed. If the real arm fails, improve the decoder, proposal pool or target first. If only prediction fails, improve transition supervision. If all recover the same quality, test whether static parent context already suffices. Use identical parent context in the sibling-swap check and prohibit a direction or post-action bypass around the latent. Test the decoder on queries outside the actions used for its training. A direct scorer of (parent, first action, second query) is the most important competing explanation.

| Comparison | What it isolates |
|---|---|
| A-3, analytic tableau, direct scalar product | Baseline and cheap imitation |
| Direct two-gain regressor with the same rank loss | Value of decomposing siblings |
| Direct parent + action → next shortlist, equal-width two-action scorer | Whether the latent transition is needed |
| Reused parent response with I=0, randomly permuted sibling labels, direction removed | Interaction, action binding, direction |
| One shared transition with and without next-query loss, identical controller | Contribution of the objective |
| Same trained transition with planning enabled versus bypassed | Contribution of planning at inference |

Track gain calibration by direction, within-parent regret, top-k child proposal regret, reversed-direction penalty, interaction MAE, and held-out joint objective error. For proposal progress a provisional target is halfway from 0.2313 toward 0.1137, about **0.173** on comparable children with two slots. Recompute the endpoints on each new evaluation panel. This is a diagnostic, never a substitute for the parent gate. For the real branching policy apply ranking predictions only. Infeasibility, incumbent acceptance and pruning always require solver verification.

**Cost and confirmation.** Charge preprocessing, basis work, candidate proposal, all queries and controller inference. The [300-second budget](../../results/latent_corr/wm_budget_vs_A3.txt) allows about 0.72–0.74 ms extra per node for +0.25 points and 1.33–1.43 ms for +0.50 points depending on the assumed gain curve. The four-instance 1,000-node budget is a different horizon. A selective gate must justify its own cost, with random selection at equal coverage. On fresh seeds compare A-3 and the strongest direct alternative against the planned system at 300 s, then hard at 600 s and easy time to proof. Predefine the paired primary claims, adjust for multiple comparisons, aggregate seeds within instance, and report primal gap and integral alongside the dual results. Run default SCIP and matched periodic LP diving in the same controlled environment. **A faster imitation model is useful. Evidence for CutWorld's original claim requires showing that using predicted successors causally improves decisions and wall-time performance beyond direct controls.**

## 5. Primary literature and boundaries of the claims

Sources below link to the primary paper. Dates for preprints refer to the consulted text. Code links identify author-reported releases, not reproduced external experiments. A dash means no release was verified for this note.

| Paper | Year / source | Approach, test, result and implication | Code |
|---|---|---|---|
| [Farahmand, Barreto & Nikovski, Value-Aware Loss](https://proceedings.mlr.press/v54/farahmand17a/farahmand17a.pdf) | AISTATS 2017 | Transition error measured through functions used in planning. Theory gives a reason to specify the class of queries before choosing a reconstruction loss. | — |
| [Grimm et al., Value Equivalence](https://arxiv.org/pdf/2011.03506) and [Proper Value Equivalence](https://arxiv.org/pdf/2106.10316) | NeurIPS 2020/21 | Bellman updates for selected policies and functions, then policy-value fixed points. A small query set can be insufficient. Our two-child queries are an adaptation, with no optimality guarantee for coupled B&B. | [PVE](https://github.com/chrisgrimm/proper_value_equivalence) |
| [Downey et al., Practical Learning of Predictive State Representations](https://arxiv.org/pdf/1702.04121) and [Baisero & Amato, Reconciling Rewards with PSRs](https://arxiv.org/pdf/2106.03926) | 2017/21 preprints | Predictive filtering can miss rewards in POMDPs. Test action sequences and objective responses together. Solver partial observability is not assumed. | [R-PSR](https://github.com/abaisero/rl-rpsr) |
| [Voelcker et al., Value Gradient Weighted MBRL](https://arxiv.org/pdf/2204.01464) | ICLR 2022 | Evaluates value-sensitive error versus MSE and value-aware learning in control. For CutWorld use measured ranking costs first. The existing critic is too weak to supply reliable gradients. | [VaGraM](https://github.com/pairlab/vagram) |
| [Voelcker et al., λ-models](https://arxiv.org/pdf/2306.17366) and [Calibrated Value-Aware Model Learning](https://arxiv.org/pdf/2505.22772) | 2024/25 preprints | Compare model rollouts and bootstrap targets, including continuous control and bias in stochastic settings. Fixed solved LP labels avoid a moving value target at the first step. No implication that these LPs are stochastic. | [CVAML](https://github.com/adaptive-agents-lab/CVAML) |
| [Schrittwieser et al., MuZero](https://arxiv.org/pdf/1911.08265) | Nature 2020 | Reward, policy and value heads trained across imagined actions in games. Reuse a transition across queries. Its ordinary trajectory backup does not model two mandatory proof obligations. | — |
| [Vakalis, Operator-on-F](https://arxiv.org/pdf/2607.04464) | 2026 preprint | TD-MPC2 control diagnostics find disagreement between reward errors and planning performance across model sizes. Evaluate our decoder on predicted and real successors separately. Exploratory evidence. | [Code](https://github.com/DonnaVakalis/operator-on-F) |
| [Elmachtoub & Grigas, Smart Predict, then Optimize](https://arxiv.org/pdf/1710.08005) and [Mandi et al., Learning to Rank](https://arxiv.org/pdf/2112.03609) | Management Science 2022 / ICML 2022 | Decision loss versus coefficient error, then pointwise, pairwise and listwise ranking on tasks including shortest path, matching and scheduling. Our proposed pair weights use actual comparator regret, not an invocation of an SPO+ theorem. | [Ranking](https://github.com/JayMan91/ltr-predopt) |
| [Scavuzzo et al., Tree MDPs](https://arxiv.org/pdf/2205.11107) | NeurIPS 2022 | Tree policy gradient gives more local credit than temporal RL in MILPs. Test both children and check assumptions about node-selection coupling. | [Code](https://github.com/lascavana/rl2branch) |
| [Strang et al., PlanB&B](https://arxiv.org/pdf/2511.09219) | 2026 preprint v4 | DFS planning, policy/value, branchability and tree consistency. Tree-size results and SB alignment differ. The DFS equivalence does not justify our best-bound recurrence. This is direct prior art for imagined branching. | — |
| [Gupta et al., Lookback for Learning to Branch](https://arxiv.org/pdf/2206.14987) | TMLR 2022 | Parent-as-target and smoothing against GNN imitation, up to 22% fewer nodes and 15% faster on their benchmarks. Their SB-parent observation differs from A-3 parent proposals here. Include lookback as a control. | — |
| [Le Bodic & Nemhauser, Abstract Branching](https://arxiv.org/pdf/1511.01818) | 2016 manuscript | Repeated-gain recurrence and ratio score. Reports about 5% geometric mean time and node improvement on MIPLIB 2010 tree instances versus SCIP default. Our rate audit tests its assumptions locally. | — |
| [Patel, Discounted Pseudocosts](https://arxiv.org/pdf/2407.06237) and [Shah & Dey, Improving Full Strong Branching](https://arxiv.org/pdf/2507.09455) | 2024/25 preprints | One-level future credit and incumbent-aware asymmetric scores on MIPLIB. Benefits depend on solver context. Add a discounted pseudocost and an incumbent-aware direct control when testing those situations. | — |

The proposed contribution remains a hypothesis. Existing work already covers latent branching search, direct imitation, value-aware losses, and parent-child regularisation. The distinctive experiment is whether **one parent-only transition predicts which new actions matter, how their gains change and how a controller should use them**, at a cost that wins under best-bound search.
