# What a CutWorld transition needs to preserve

11 December 2026 · Research synthesis for the Set Cover model. The companion [cut report](../../agent-bridge/from-codex/2026-12-09-setcover-cuts-report.md) specifies the separation action. No new experiments underlie either note.

## Questions

1. What is the correct successor for a branch, a dive and a separation round?
2. Which errors can change an action choice even with low latent reconstruction error?
3. Which parts of the state can be updated exactly, and what does the literature establish about rollout depth?

## Primary readings

| Paper | Result and scope | Consequence for CutWorld |
|---|---|---|
| Farahmand, Barreto & Nikovski, AISTATS 2017, *Value-Aware Loss Function for Model-based Reinforcement Learning* | Measures transition discrepancy through expected successor values over a specified value-function class. Gives a finite-sample bound and compares with maximum likelihood on a simple problem. [Proceedings and PDF](https://proceedings.mlr.press/v54/farahmand17a.html) | Specify the quantities the planner reads. Small error on the parent value or global embedding can coexist with a wrong ordering of actions. |
| Scavuzzo et al., NeurIPS 2022, *Learning to Branch with Tree MDPs* | Formalizes tree-structured credit assignment and compares tree-based RL with temporal formulations for MILP branching. The objective and environment assumptions matter when transferring the result to a live solver. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/756d74cd58592849c904421e3b2ec7a4-Abstract-Conference.html) · [Code](https://github.com/lascavana/rl2branch) | Separate the two-child branching objective from the one-child objective of a dive. Shared incumbents, global cuts and node order couple real subtrees. |
| Strang et al., AAAI 2026, *Planning in Branch-and-Bound* | Uses distinct child updates at the chosen variable and propagates them across the bipartite graph. The full planner/training system improved on earlier RL methods on four MILP families. [Paper](https://arxiv.org/abs/2511.09219) · [Authors’ transition](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/config/milp/model.py#L103-L157) | Gives a structural alternative to conditioning every variable on a shared global residual. The paper leaves the standalone effect and cost of this substitution in CutWorld open. |
| Janner, Fu, Zhang & Levine, NeurIPS 2019, *When to Trust Your Model* | Uses short simulated trajectories started from real states to improve policy learning on continuous-control tasks. Analyzes the trade-off between using the model and accumulating error. [Authors’ paper and results](https://jannerm.github.io/mbpo-www/) · [Code](https://github.com/jannerm/mbpo) | Supports short rollouts and returning to observed states as a design candidate. Its policy-training analysis supplies no optimal depth or solver-time guarantee for MILP search. |
| Ye et al., NeurIPS 2021, *Mastering Atari Games with Limited Data* | EfficientZero includes a consistency target between a projected imagined state and the encoding of the observed successor, alongside policy and value objectives. The empirical task was Atari. [Paper](https://arxiv.org/abs/2111.00210) · [Training code](https://github.com/YeWR/EfficientZero/blob/main/core/train.py) | Supervise the actual directed child and retain that supervision when the encoder changes. State consistency complements a decision-relevant target. |

## Define a different outcome for each decision

| Decision in the solver | What changes exactly | Useful prediction |
|---|---|---|
| Branch on a fractional binary variable | Two subproblems with the variable fixed to 0 and 1. Each is subject to the same inherited rows and its own bounds. | Direction-specific LP status and bound gain. If the policy seeks less tree work, estimate both children's work under a named continuation policy and incumbent convention. Lower-bound gain is a proxy for that outcome. |
| Dive by fixing one variable | One partial assignment. Track fixed variables, cost already committed, rows already covered and available columns exactly. | Probability that a specified repair policy finds a cover within budget, and its objective conditional on success. Ranking only the successful repairs biases toward risky fixings. |
| Run one more separation round | A valid batch adds rows to the LP at the same node. Bounds on variables can stay unchanged while the feasible relaxation, optimal face and basis change. | Probability of finding useful cuts, next LP-bound gain and elapsed time. Model “empty batch” explicitly. The alternative is the value of advancing search under the same remaining budget. |

**Design implication.** Keep the exact partial assignment and sparse row–column graph alongside the latent. Let a fixing update incident covering rows, then propagate that change to variables sharing those rows. Keep residual learned dynamics for LP-sensitive quantities such as fractional status, bound change and completion difficulty. For a cut transition, encode the added row coefficients, sense, RHS and validity scope, or the separator/budget and its distribution of possible outcomes if the rows have yet to be generated. Active cuts are part of the relaxation. A state containing only the original graph and the history of branch decisions can alias nodes with different next LP solutions. Time predictions can also depend on the basis, warm start and hardware.

**A Set Cover consequence that removes a learning problem.** With only binary variable fixings in the original monotone covering formulation, a partial assignment has a feasible completion if and only if every uncovered row has at least one free column. Necessity follows from that row. For sufficiency, set every free variable to one. A column fixed to one therefore cannot destroy feasibility, and fixing a genuinely fractional LP variable to zero also preserves *existence* of a binary completion: if it were the sole remaining column in an uncovered row, that LP row would already force its value to one. The witness may be very expensive. An objective cutoff, additional non-cover constraints, or a different problem family changes the argument. Globally valid cuts preserve the integer witnesses. This makes a generic infeasibility head a weak primary objective on this family. Learn the cost of a cheap completion or the attainable improvement over the incumbent. Any repair-success label must specify the repair algorithm, work budget and objective threshold. It measures algorithmic success within that budget.

**Why the loss matters.** For a fixed candidate set let Q(a) be expected utility under a declared continuation. If every predicted score has absolute error at most ε, the action maximizing the prediction loses at most 2ε against the best candidate. This follows by applying the error bound to the selected and optimal actions; a unique best action with margin greater than 2ε is preserved. This elementary result requires a uniform score-error bound and the same candidates. Average latent MSE, agreement on an expert action, and an LP bound target alone establish none of those assumptions. A nearly tied action can be harmless to get wrong, while a rare reversal with a large margin can dominate solver cost.

**Where the present model diverges.** Phase 3 already contains state reconstruction and optional overshooting. Phase 4 allows the encoder to change and compares an imagined value with the parent's value after a direction-free step. Multi-step deployment also removes already chosen variables from an inherited mask, although reoptimization can change which other variables are fractional. The corresponding design priorities are directional real-child targets through joint training, action embeddings derived from the imagined state, and a distinction between known fixed bounds and predicted LP fractionality. An infeasible child needs a status outcome rather than a fabricated finite LP value. [Joint training](../../bnb_wm/training/trainer.py#L849) · [Rollout](../../bnb_wm/model/world_model.py#L304)

**Scope of a positive claim.** A model can improve the incumbent in a timed dive, reduce search work for the same proof objective, or save separation time. Each is a different claim. A cheaper direct action-value predictor could already capture the one-step benefit. A reusable transition earns its added cost when later decisions actually depend on the predicted change. Real LP solves and solver certificates retain responsibility for bounds, pruning and feasibility.

## Citation from the publisher record

```bibtex
@inproceedings{farahmand2017valueaware,
  title={Value-Aware Loss Function for Model-based Reinforcement Learning},
  author={Farahmand, Amir-Massoud and Barreto, Andre and Nikovski, Daniel},
  booktitle={Proceedings of the 20th International Conference on Artificial Intelligence and Statistics},
  series={Proceedings of Machine Learning Research},
  volume={54},
  pages={1486--1494},
  year={2017},
  url={https://proceedings.mlr.press/v54/farahmand17a.html}
}
```
