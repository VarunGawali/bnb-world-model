# What can landmark dynamics and cut-selection methods teach CutWorld?

9 December 2026 · Compared against the corrected solver on `claude/pensive-ramanujan-9z4hey`. This is a design review. All comparisons proposed below are prospective.

## Questions

1. What information about a fixing survives one imagined transition and can guide the next decision?
2. Can we distinguish an inaccurate transition from a child-scoring rule that would fail even given real children?
3. How much bound improvement is available from choosing among our actual candidate cuts?
4. Which evidence would justify learning a single-cut score, a batch selector, or a richer cut generator?

## Findings from the literature

| Work | What the authors studied and found | Transfer to CutWorld |
|---|---|---|
| Strang et al., *Planning in Branch-and-Bound*, AAAI 2026 | The model marks the selected variable differently in each child, then passes messages from variables to constraints and back. Search generates improved branching targets. The authors report improvements over previous RL methods on Set Cover, auctions, independent set and multiple knapsack. Their release supports policy-only and search evaluation and records nodes and solving time. [Paper](https://arxiv.org/abs/2511.09219) · [Transition code](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/config/milp/model.py#L103-L157) | Closest architectural comparator. Test one bipartite update after a fixing against our existing transition at matched supervision and measured cost. The published gain bundles search, targets and architecture. |
| Ye et al., *Mastering Atari Games with Limited Data* (EfficientZero), NeurIPS 2021 | On Atari 100K the full system achieved above-human mean normalized score under a limited interaction budget. Alongside value and policy objectives, it compares projected imagined states with projected encodings of actual future observations. The headline result covers several changes together. [Paper](https://arxiv.org/abs/2111.00210) · [Training code](https://github.com/YeWR/EfficientZero/blob/main/core/train.py) | A precedent for supervising the outcome of an action through joint training. For MILPs we can additionally check both child LPs and measure the cost of choosing the wrong variable. |
| Paulus et al., *Learning to Cut by Looking Ahead*, ICML 2022 | NeuralCut imitates the best immediate LP bound gain among candidate cuts. Adding one cut per round for 30 rounds, it achieved the best reversed integrality-gap-closed integral among the compared learned and hand-designed rules on three of four synthetic benchmarks. Packing had little room to improve. In a verification application it reached a similar median root bound with 20–40% of SCIP’s cut count. Reported downstream time savings exclude root time. [Paper, Tables 1 and 3](https://proceedings.mlr.press/v162/paulus22a.html) | Measure an expensive single-cut reference on our own pools. Compare local gains and full wall time, including selection and LP reoptimization. |
| Tang, Agrawal and Faenza, *Reinforcement Learning for Integer Programming: Learning to Cut*, ICML 2020 | An agent chooses Gomory cuts sequentially as the LP changes. Against hand-designed rules, the authors report improvements in cuts to optimality or gap closed on packing, binary packing, planning and max-cut. They also evaluate downstream branch-and-cut. [Paper](https://proceedings.mlr.press/v119/tang20a.html) · [Code](https://github.com/Wenbo11/learntocut) | Supplies an alternative decision protocol. Our live selector picks a batch before seeing the reoptimized LP. Re-solving after each cut can expose redundancy and incurs additional LP cost. |
| Wang et al., *Learning Cut Selection for Mixed-Integer Linear Programming via Hierarchical Sequence Model*, ICLR 2023 | HEM treats the fraction of candidates to select and their ordered selection as learned decisions. The SCIP release includes a Set Cover configuration using solving time as reward. [Paper](https://openreview.net/forum?id=Zob4P9bRNcK) · [Code and configuration](https://github.com/MIRALab-USTC/L2O-HEM-Torch) | Relevant when different cuts work well in isolation but their combination or number matters. First compare independent top-k with a simple diversity filter and a variable cut budget. |

## Dynamics model

The encoder sees the constraint matrix. During imagination, the Transformer updates a global latent, and a shared MLP updates each variable using its own embedding, the global child latent and the action embedding. For example, setting a covering variable to one satisfies every row containing it. PlanB&B gives that information an explicit route to other variables sharing a row. CutWorld asks its embeddings to retain enough information to recover the effect. Also, the current branching rollout inherits the root fractional-candidate mask and removes chosen variables. A real LP re-solve can make other variables integral or fractional. This changes which second action is available even when a scalar bound prediction looks accurate. [Variable transition](../../bnb_wm/model/dynamics.py#L98) · [Rollout and mask](../../bnb_wm/model/world_model.py#L304)

CutWorld already has one-step global and per-variable targets and optional multi-step latent and bound losses. The multi-step loss receives later action embeddings from the encoded trajectory. In deployment the policy reads the predicted variable embeddings to select and represent the next action. Phase 4 also updates the encoder without retaining the transition objective, and trains an imagined value toward the parent value in a direction-free call. These mismatches make a poor rollout ambiguous evidence about the Transformer. [Sequence objective](../../bnb_wm/training/trainer.py#L558) · [Multi-step objective](../../bnb_wm/training/trainer.py#L367) · [Joint objective](../../bnb_wm/training/trainer.py#L849)

**Discriminating comparison.** On held-out instances, save the same parent and candidate shortlist. Solve both directions for every shortlisted variable. Score (a) the current policy, (b) imagined children, and (c) encoded real children using the same child-scoring rule as in (b). Compare these choices against a separately defined target, such as measured search work under a fixed continuation and incumbent, with truncation recorded. For a dive, rank individual directions by feasible completion and repaired objective under the same repair policy and budget. A child LP bound is directly observable and useful for calibration. It is a different target from either search effort or feasible completion cost.

- If real-child scores have little advantage over the policy, revisit the scoring target before the transition architecture. If real-child scores help and imagined scores lose that advantage, first preserve directional child supervision through Phase 4. Then compare the current transition with one graph update under identical targets.
- At depths 1, 3, 5 and 10, replay the same fixing IDs and directions while deriving action embeddings from the imagined state. Track candidate-set agreement, child-bound error, and action regret (loss in measured outcome from the chosen action) against a frozen-state control. For variable-length paths report counts per depth and early termination. Compare a direct predictor of directional outcomes using the same parent and action. Its inference cost sets a practical bar for a reusable state.
- For end-to-end attribution, keep the policy/fractionality shortlist, solver, budget and seeds fixed and vary only the scoring rule. Report paired instance-level uncertainty and include inference time. For imagined diving, time to a verified incumbent and primal integral measure the intended benefit.

## Cutting planes

CutWorld generates a globally valid root Gomory pool from the solver’s original Set Cover formulation and reuses it at later nodes. In the reported attention row it ranks violated candidates by a blend of raw violation rank and parameter-free attention rank, commits up to the cap, then re-solves once. Phase 5 trains a separate scorer. The collector attempts single-cut gain labels, but a documented normalized-matrix reconstruction error produced an inequality violated by an original feasible binary solution. The live solver has its own generator path. Consequently, the reported ablation measures the deployed ranking heuristic, and the historical collection path needs independent validity checks before its labels can support a supervised comparison. [Root generator](../../bnb_wm/solver/gomory.py) · [Live ranking](../../bnb_wm/solver/neural_bnb.py#L802) · [Phase 5](../../bnb_wm/training/trainer.py#L958) · [Collector reconstruction](../../scripts/collect_with_cuts_v2.py#L237)

**Discriminating comparison.** For held-out roots, snapshot the original LP and candidate pool. From that same LP, measure each verified cut's reoptimized lower-bound gain. Record empty pools, one-candidate pools, solver statuses, ties, duplicate directions and label coverage. Within each informative pool compare the best measured single cut with random, raw violation, efficacy (violation divided by the row norm), and the live attention rule. Record paired absolute gains and regret. Scaling both sides of a cut by a positive constant leaves its feasible region and efficacy unchanged, while raw violation changes. SCIP’s hybrid selector is a reference for efficacy, alignment with the objective and filtering nearly parallel cuts. [SCIP hybrid selector](https://github.com/scipopt/scip/blob/master/src/scip/cutsel_hybrid.c)

- **Little spread between single cuts.** Evaluate the gain and reoptimization cost of adding several distinct valid cuts together versus no cuts. Joint gains can exist even when each single cut has zero gain. If the full pool also barely moves the root bound, investigate fresh valid separation rounds or another appropriate separator before training a ranker.
- **One-cut choices matter.** Regenerate labels on verified rows, connect the actual trained head to the live selector, and compare how much of the best measured gain it recovers over efficacy. Start with one cut per round so the comparison matches the labels.
- **Single-cut winners make redundant batches.** Compare a diversity-aware greedy rule, sequential selection with reoptimization, and an adaptive number of cuts. A HEM-style model becomes a candidate if a cheap rule leaves meaningful improvement. Charge every re-solve and include a no-cuts control.
- **Solver impact.** Root bound gain and LP iterations diagnose the mechanism. A paired end-to-end run with the same branching policy and an equal wall-time limit tests whether the improvement persists. Measure dual-bound progress over time, final proven gap using verified incumbents, and selection plus re-solve time. For these unsolved instances, label any gap relative to a reference incumbent explicitly.

## Reading priority

Read PlanB&B's transition beside CutWorld's rollout first, then NeuralCut's lookahead expert and Table 1 beside CutWorld's selector. EfficientZero helps interpret a failed child-prediction test. Tang and HEM address progressively more involved decisions once the root cut-pool measurements justify them. A focused claim for the project could be improved primal solutions from imagined dives or improved bound progress from selected cuts. Each requires its own paired result against a cheap alternative.

## Bibliography addition for the preprint

The repository bibliography already includes Tang, Paulus and Wang. The most directly relevant additional branching citation is provided in the PlanB&B release. [Authors’ citation](https://github.com/abfariah/planbb#citation)

```bibtex
@inproceedings{strang2026planning,
  title={Planning in Branch-and-Bound: Model-Based Reinforcement Learning for Exact Combinatorial Optimization},
  author={Strang, Paul and Alès, Zacharie and Bissuel, Côme and Juan, Olivier and Kedad-Sidhoum, Safia and Rachelson, Emmanuel},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={30},
  pages={25627--25635},
  year={2026}
}
```
