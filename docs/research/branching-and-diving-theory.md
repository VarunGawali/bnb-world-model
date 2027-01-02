# What must CutWorld predict after a fixing?

9 December 2026 · CutWorld revision `03580e7`

## Research questions

1. Which consequence of a fixing determines its usefulness for branching and for primal diving?
2. When are two directional scores sufficient, and when is a reusable child state valuable?
3. Which consequence can a Set Cover solver update exactly, and which requires prediction?
4. What comparison would distinguish an unsuitable score from an inaccurate transition?

## Three readings

**Scavuzzo, Chen, Chételat, Gasse, Lodi, Neil Yorke-Smith and Aardal, NeurIPS 2022.** *Learning to Branch with Tree MDPs* derives a policy-gradient theorem for tree-structured decisions. The authors report better credit assignment and improved learning convergence relative to a temporal formulation. Their release compares imitation, temporal RL and tree variants on families including Set Cover and auctions, and selects models using validation node count. For a fully expanded binary search tree with a specified continuation policy, the number of nodes below a branching decision is one plus the sizes of both child subtrees. Using this identity to learn a local action score requires care when siblings share an incumbent, globally valid cuts, or a wall-time budget. A subtree measured with a fixed incumbent answers a more controlled question than its contribution to a live solve. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/756d74cd58592849c904421e3b2ec7a4-Abstract-Conference.html) · [Author's abstract](https://github.com/lascavana/lascavana.github.io/blob/HEAD/_bibliography/papers.bib) · [Training release](https://github.com/lascavana/rl2branch/blob/798b1f9402a621c8eff68277430928c5609ab755/05_train_rl.py)

**Strang, Alès, Bissuel, Juan, Kedad-Sidhoum and Rachelson, AAAI 2026.** *Planning in Branch-and-Bound* learns a branching policy using a model of both children and Monte Carlo tree search. Its transition gives the selected variable a different embedding update in each child, propagates variable features to constraints, then propagates constraint features back to variables. The author reports improvements over earlier RL methods across four benchmark families. The release includes a Set Cover checkpoint, policy-only and test-time-search evaluation, with node count, time, LP iterations and dual gap among the recorded metrics. The published comparison bundles transition architecture, training targets and search. Attributing the result to message passing alone requires a controlled comparison. [Author's summary](https://github.com/abfariah/abfariah.github.io/blob/HEAD/_publications/planbb.md) · [Paper](https://arxiv.org/abs/2511.09219) · [Exact transition](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/config/milp/model.py#L103-L157) · [Evaluation protocol](https://github.com/abfariah/planbb/tree/198eebf302184748ec9f8d2d0a2f812d5c52ad2a)

**Grimm, Barreto, Singh and Silver, NeurIPS 2020.** *The Value Equivalence Principle for Model-Based Reinforcement Learning* defines equivalence relative to a specified set of policies and value functions. Two models are equivalent for those sets if their Bellman updates agree on them. The result supplies a criterion for what a planner must preserve. Its transfer to CutWorld is a hypothesis because our branching score sums contributions from two children and our dive selects one direction. A practical diagnostic is to measure action ranking and the downstream cost of a wrong choice alongside latent reconstruction. Equal rankings on a sample are weaker evidence than Bellman equivalence. [Paper](https://arxiv.org/abs/2011.03506) · [Independent reproduction with discrete and continuous-control experiments](https://github.com/RajGhugare19/VE-principle-for-model-based-RL)

## A four-variable Set Cover example

There are four binary variables A, B, C and D with costs 1.2, 1, 1 and 1. Each unordered pair of variables defines a row requiring at least one of the two. The root LP sets every variable to one half at cost 2.1. The table uses child LP solves and independent enumeration of all 16 binary assignments. A lower objective is better.

| Fixing | LP lower bound | Gain over root | Child LP status | Cheapest binary completion |
|---|---:|---:|---|---:|
| A = 0 | 3.0 | 0.9 | Integral, B = C = D = 1 | 3.0 |
| A = 1 | 2.7 | 0.6 | B, C, D each one half | 3.2 |
| B = 0 | 3.2 | 1.1 | Integral, A = C = D = 1 | 3.2 |
| B = 1 | 2.6 | 0.5 | A, C, D each one half | 3.0 |

**Branching.** Adding directional gains prefers B (1.6 versus 1.5). Maximizing the weaker child's gain prefers A (0.6 versus 0.5). Both rankings use exact child information. Neither calculation establishes which branch yields less total search work. In CutWorld's Neural-Best row, when rollout runs at depth one, the code sums predicted reward plus discounted value over both children and subtracts the sum of their predicted size penalties. The policy/fractionality blend shortlists candidates. Calibrating each head and the relative scales matters even with a perfect transition. [Branch selection](../../bnb_wm/solver/neural_bnb.py) · [Rollout return](../../bnb_wm/model/world_model.py) · [Benchmark row](../../configs/benchmark_rows.yaml)

**Diving.** Going down on B gives an immediate cover of cost 3.2. Going up on B preserves a completion of cost 3.0 but leaves three fractional variables. For A, the down branch immediately returns the cheaper cover. An algorithm tuned for time to first feasible solution can reasonably prefer a different move from one tuned for best objective by a deadline. The objective, continuation policy, repair rule and time budget jointly determine the target.

**Representation.** After A = 1, its three incident rows are satisfied and the remaining rows form a triangle. After A = 0, the same three rows force B, C and D to one. Maintaining row coverage, remaining free columns and these elementary implications requires no learned transition. LP reoptimization then supplies quantities such as fractionality and reduced costs. On this example symmetry makes several next actions equally good; a tie-aware measure avoids penalizing equivalent choices. The example checks the semantics. It supplies no performance estimate for trained models.

## What the three architectures buy

| Design | Information available after a candidate fixing | Distinguishing question |
|---|---|---|
| Direct directional scores | One or more scalars per child, e.g. predicted LP gain or expected completion cost | Can a cheap predictor rank the first move well enough? A scalar score can already forecast a long-horizon outcome under a fixed continuation policy. |
| CutWorld latent transition | A predicted global latent and one updated embedding per variable. Each update reads the variable's parent embedding, selected-variable embedding and predicted global latent. | Can the compressed representation support choosing among several different second moves? History is useful only if it improves that choice beyond what the current state and exact fixings provide. |
| Graph-based child transition | Separate direction-dependent child graphs with explicit constraint-to-variable propagation | Does preserving incidence during the update help on variables overlapping the fixed column, and is the improvement worth its inference cost? PlanB&B supplies a concrete reference design. |

For Set Cover diving, a fourth useful control is a frozen parent representation plus exact row coverage and a cheap rule that updates candidate scores from uncovered rows. Compare against that same information in the learned models. Strong performance by this control would favor a simpler heuristic. A residual benefit from learned prediction would identify the part of the next decision that exact bookkeeping leaves unresolved. [CutWorld per-variable update](../../bnb_wm/model/dynamics.py) · [Neural diving precedent](https://arxiv.org/abs/2012.13349)

## How to interpret the next comparison

Choose held-out parent nodes, one fixed candidate shortlist and a common continuation rule. For branching, rank candidates using (i) the parent baseline, (ii) predicted children with the existing scoring heads and (iii) LP-resolved, re-encoded children with the same heads. Handle terminal and infeasible children explicitly in both child-based methods. To isolate transition error, give both methods identical action masks and scalar context; then repeat with the information each would actually have at deployment. Score each selected action independently, for example by summing both child subtree sizes on small solvable instances with a fixed incumbent and continuation policy. Record shortlist coverage against a wider set of probed candidates. Real children serve as a diagnostic control; the learned heads can still misrank them.

| Observation on matched instances | Design implication |
|---|---|
| Real and predicted child scoring both fail to improve the baseline | Investigate the score, shortlist and reference endpoint first. A larger dynamics model has little demonstrated headroom under this score. |
| Real-child scoring helps, predicted-child scoring loses the gain | Localize the transition error by direction and overlap with the fixed column. Compare the global-latent update with a graph update and the bookkeeping control. |
| Predicted children help per decision but lose at equal time | Measure the throughput trade-off. A cheap directional predictor or selective planning on uncertain nodes becomes a credible alternative. |
| A scalar predictor matches the first move; a reusable state improves the second | This is evidence for sequential adaptation. Follow it with a timed diving comparison under identical fixing, repair and feasibility checks. |

For diving, start with identical first fixings and assess the *second* choice against a fixed-budget feasible completion. Report tied actions, terminal paths, feasibility rate, objective by deadline and inference cost. Compare frozen, exact-bookkeeping and learned updates on paired instances. Judge branching and diving separately because a useful proof-search score can favor the wrong direction for a primal dive.

**Scope.** This is a design review based on the cited formulations, author materials, released code and an exact toy calculation. Solver performance numbers for the historical CutWorld checkpoint and head-to-head performance against PlanB&B were not independently reproduced here.
