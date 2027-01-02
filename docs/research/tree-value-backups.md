# Can imagined descendants improve a branching decision?

14 December 2026 · CutWorld at `a3ad2a8` · Literature review and descriptive replay

**Questions.** What does a backward pass add to the existing rollout? What should a node value predict? How should two children and several horizons be combined? Which observation would justify spending more computation on imagination?

## Summary

- Reversing the order of the same return calculation gives the same score. Intermediate estimates help only if they contain useful information about the remaining outcome.
- For selecting a branching variable, predict **the combined work of both child subtrees** under a specified continuation rule. A single imagined dive omits its siblings.
- CutWorld already backs up a return. Its value head predicts current bound progress, while the terminal term calls for future return. The work heads also use logarithmic units. Resolve those issues before increasing rollout depth.
- Start with a two-level backup on real children, then replace real transitions with learned ones. Keep a direct parent-only predictor and the product-SB policy as controls.
- Treat adaptive depth as an empirical question. The old imagined score saved work on 18 of 99 recorded parents and added work on 46. No result here establishes that deeper imagination improves solve time.

## What the six papers show

| Paper | Setting and comparison | Finding and transfer to CutWorld |
|---|---|---|
| [1] Sutton, 1988, *Machine Learning* | Bounded random walks. Prediction error across TD(λ) and supervised TD(1), with different learning rates. | In the single-presentation experiment, the best λ was near 0.3 (Figs. 4–5). Intermediate predictions can improve credit assignment. The number is specific to this experiment. TD updates from experience and inference-time aggregation are different operations. |
| [2] Feinberg et al., 2018, MVE | Fully observable HalfCheetah, Swimmer and Walker2d. MVE-DDPG vs DDPG, imagination buffer and removal of TD-k. Return vs environment steps and critic error. | Roll forward for H steps and bootstrap once. Train the critic at intermediate states with the remaining horizon. In the perfect-dynamics cheetah experiment, a longer horizon eventually hurt without TD-k (Fig. 6). Check whether a critic trained on real encodings works at the imagined states where it is queried. |
| [3] Buckman et al., NeurIPS 2018, STEVE | Continuous control including Humanoid. Episode reward vs samples for DDPG, MVE, ensembles, uniform and fixed-λ mixtures. | Ensembles estimate uncertainty **in each return target**. Adaptive weighting helped on Humanoid (Eq. 7, §§4.2–4.4). The derivation neglects bias and approximates targets as independent. Shared prefixes make that assumption risky here. |
| [4] Hafner et al., ICLR 2020, Dreamer | 20 visual control tasks. Episode return and learning efficiency. Horizon ablation against PlaNet and an actor without value prediction. | The critic predicts rewards beyond the imagined horizon. Mixing bootstrapped returns made performance less sensitive to horizon length (Eqs. 5–6, Fig. 4). Dreamer trains an actor through imagined trajectories. CutWorld can borrow its return estimator without differentiating through discrete solver choices. |
| [5] Schrittwieser et al., MuZero, 2019 preprint, 2020 publication | Go, chess, shogi and Atari. Elo or human-normalized score, AlphaZero and varying search budgets. | Search backs up rewards plus a leaf estimate, updating visit statistics. Training supervises reward, value and search policy over real action sequences. More search helped Go much more than Atari, where gains plateaued around 100 simulations in the cited version (Figs. 1, 3, backup Eq. 3). Simulation count and rollout depth are separate budgets. |
| [6] Scavuzzo et al., NeurIPS 2022, Tree MDPs | MILP branching including Set Cover and auctions. Release compares temporal RL, tree RL with DFS or objective limit, and imitation. Validation uses shifted geometric mean node count. | Tree-based policy gradients assign credit through descendants. The authors report better learning convergence. Their implementation contrasts a negative subtree count with a chronological remaining-node target. The result supports subtree credit assignment. Learned latent transitions still need separate validation. |

## Where CutWorld diverges

The [solver](../../bnb_wm/solver/neural_bnb.py#L1012-L1062) passes [configured return mode](../../bnb_wm/solver/config.py#L40-L49) into [the batched rollout](../../bnb_wm/model/world_model.py#L319-L448). It sums down and up children, averages alternative next variables uniformly over the selected top candidates and bootstraps the frontier. With the same rewards, terminal values, weights and masks, a backward recursion and the existing forward accumulation are algebraically equivalent.

**The quantity being predicted matters.** Let p be normalized LP bound progress. The [reward target](../../bnb_wm/data/datasets.py#L1118-L1123) is the difference in p. The [value target](../../bnb_wm/training/trainer.py#L874-L882) is p itself. Ignoring size penalties, one perfect step on a single edge scores

```text
(p_child − p_parent) + γ p_child = (1 + γ) p_child − p_parent.
```

This reuses achieved progress. With γ = 1 on a single path it gives twice the final progress minus the starting progress. **That alone cannot explain poor one-step rankings** when both children receive the same scoring formula at a fixed parent. The result is a positive affine transformation of the summed gains. The concern is the interpretation as remaining return, imperfect heads, unequal branch termination and mixing units at depth. Moreover, with a common exact cutoff and undiscounted progress ending at 1, every completed single path from p earns the same total, 1 − p, however much work it required.

**Two further issues affect deeper rollouts.**

1. The [size and cost heads](../../bnb_wm/training/losses.py#L159-L191) fit log(1 + count). With tree IDs, [both targets](../../bnb_wm/data/datasets.py#L383-L391) can be the same count. Adding log predictions across siblings changes the ordering. For example, child counts (1, 50) total 51 and (10, 10) total 20, yet the first has the smaller log sum because 102 < 121. Estimate expected work in count units. Applying expm1 to a fitted log mean alone does not recover the arithmetic mean. Charge each expanded node once.
2. The [mask](../../bnb_wm/model/world_model.py#L360-L370) starts with the parent's fractional candidates and [removes chosen variables](../../bnb_wm/model/world_model.py#L423-L440). Reoptimization can change which other variables are fractional. Also, when both children survive, averaging over subsequent actions still leaves twice as many directions per level. With γ = 0.95 the total weight of a constant per-node contribution grows by 1.9× per level. A discount alone cannot protect against systematic deep errors.

## What the saved decisions tell us

The [99 easy parents from 20 instances](../../results/real_child/easy_scoring_variants.json) each have a common five-variable shortlist and uncensored [fixed-cutoff MF work labels](../../tools/real_child_check.py#L42-L72). Mean regret is the chosen work minus the least work in that shortlist. The reference joint-v2 policy's mean regret is **19.94**. Recounting the [saved scores](../../results/real_child/easy_scoring_variants.md) gives the following parent-level comparison.

| Alternative to the policy | Lower work | Higher work | Equal work | Mean regret | Hindsight best of policy and alternative |
|---|---:|---:|---:|---:|---:|
| Imagined child score | 18 | 46 | 35 | 26.52 | 15.25 |
| Same composite on real children | 21 | 39 | 39 | 23.29 | 14.57 |
| True SB product on that shortlist | 25 | 19 | 55 | 15.52 | 10.96 |

The imagined choice saved 464 nodes across its wins and added 1,115 across its losses. The final column uses outcomes unavailable at decision time. It bounds how much a perfect switch between those two choices could save on this sample. A random or weak alternative can also win occasionally. Compare a learned switch against matched random switches and parent-only features before attributing any benefit to imagined states.

To reproduce, for every row take the first argmax of each vector under `scores.phase4_best` (or the row's `sb`), index `work`, then subtract its minimum. Compare the resulting regrets to policy and average their pairwise minima for the last column. This is descriptive reuse of an existing sample with [legacy training labels](../../results/jobs/009b-label-audit/label_audit.json). The [product-SB pilot](../../results/sb_collect/label_audit.json) has different labels. No new training or solver benchmark was run.

## Proposed backup for the next experiment

Fix a cutoff, no cuts and one continuation rule π, initially most fractional (MF). In the [existing work harness](../../tools/real_child_check.py#L10-L23), a closed node costs zero, and an expanded node costs one plus both children. The optimal objective is an **offline label-generation aid only**. Never give a deployment model a future optimum. For a live solver use only its present incumbent and features known at the decision.

Let W(u) estimate remaining expansions from node u under π. For a forced first variable a, estimate work to horizon h as follows.

```text
C₀(u)    = W(u) at an open frontier
Cₕ(u)    = 0 at a certified closed node for any h
Cₕ(u)    = 1 + Cₕ₋₁(left under π) + Cₕ₋₁(right under π) for h ≥ 1
Qₕ(s,a)  = 1 + Cₕ₋₁(left under a) + Cₕ₋₁(right under a)
Qλ(s,a)  = (1−λ) Q₁ + λ Q₂                         for two levels
pick       argmin over a of Qλ(s,a)
```

For H levels, use weights (1−λ)λ^(h−1) for h < H and λ^(H−1) at H. The weights sum to one. Use γ = 1 for undiscounted work. A predicted terminal event may change estimated work only. With a conditional open-node estimate, multiply by the predicted probability of remaining open once. An unconditional work predictor already includes closure risk. Prune only with solver certificates.

**Example, illustrative only.** Suppose shallow costs for A and B are 12 and 16. The two-level estimates are 30 and 18. With λ = 0.5 the scores become 21 and 17, so B wins. This improves the decision only if the descendants reveal real future work. A single path cannot establish the missing sibling's cost. In a primal dive, where only one direction is followed, a path return instead makes sense.

## Decision protocol

1. **Build suitable labels.** Freeze the product-SB policy and a common candidate list. Generate actual two-level trees for each first candidate with the same cutoff and MF continuation. Train an expected-work head on completed independent instances, plus a within-parent ranking loss on candidate totals. Capped trees provide lower bounds. Do not call their frontier terminal. [Collected SB trajectories](../../tools/collect_sb_product.py) give gains for every candidate but expand only the chosen one, so they cannot supply all these counterfactual targets.
2. **Test the score first.** Compare policy, MF, highest cost among MF's five, true SB, direct parent-only work prediction and one- vs two-level backups using real states. Match lists, inference features and held-out instance splits. Report shortlist coverage separately. If the real-state backup cannot reduce regret, revisit W and the objective before extending the dynamics.
3. **Isolate dynamics.** Substitute imagined states while holding real continuation actions fixed as a diagnostic. Then remove that privileged information and predict valid actions and continuation in closed loop. Compare copy, shuffled child pairs and correctly matched predictions. Fit or calibrate W on the frontier distribution it actually encounters, using real outcomes. If levels 1–2 help, consider level 3. A binary rollout with one continuation already needs 2, 6 and 14 child predictions per candidate at depths 1, 2 and 3.
4. **Test reliability.** Compare λ = 0, 0.5 and 1 before adding an ensemble. Estimate uncertainty in *differences of candidate work* and check whether it predicts wrong rankings on held-out instances. The [optional latent log-variance](../../bnb_wm/model/dynamics.py#L296-L329) describes a different quantity and would require validation against return errors. Compare against equal weights, random switching at the same rate and an equally sized parent-only ensemble. Charge for every forward pass and LP probe.
5. **Decide on deployment.** Primary offline endpoint is paired change in work regret against both policy and direct work prediction, with instance-clustered intervals. Preselect the rule on validation instances. Require improved held-out regret and evidence against shuffled controls before live evaluation. Then compare easy solve rate and time, and medium proven gap at equal wall time. Shared incumbents, cuts and node ordering can change the live ranking.

## Primary sources and verification

The network blocked direct publisher and arXiv downloads. I checked the original texts for [1]–[5] in the linked public PDF copies, including their version headers. For [6] I checked the authors' abstract and implementation. I did not verify its full paper or numerical tables. The proposed work estimator and decision protocol are CutWorld hypotheses.

1. Richard S. Sutton, [Learning to Predict by the Methods of Temporal Differences](https://doi.org/10.1007/BF00115009), *Machine Learning* 3, 9–44 (1988). [Paper copy](https://raw.githubusercontent.com/MrShininnnnn/Temporal-Differences-Learning/HEAD/reference/Learning_to_Predict_by_the_Methods_of_Temporal_Differences.pdf). Original code availability unverified.
2. Vladimir Feinberg, Alvin Wan, Ion Stoica, Michael I. Jordan, Joseph E. Gonzalez and Sergey Levine, [Model-Based Value Expansion for Efficient Model-Free Reinforcement Learning](https://arxiv.org/abs/1803.00101), 2018. [Paper v1](https://raw.githubusercontent.com/darr/key_papers_in_deep_rl/HEAD/Key_Papers_in_Deep_RL/Model-Based_RL/Model_is_Learned/Model-Based_Value_Expansion_for_Efficient_Model-Free_Reinforcement_Learning_1803.00101.pdf) · [Author code](https://github.com/vlad17/mve/blob/19835bba87a2e5abc9bca653d011bf2eed68dd62/mve/ddpg/ddpg.py#L84-L146).
3. Jacob Buckman, Danijar Hafner, George Tucker, Eugene Brevdo and Honglak Lee, [Sample-Efficient Reinforcement Learning with Stochastic Ensemble Value Expansion](https://arxiv.org/abs/1807.01675), NeurIPS 2018. [Paper v2](https://raw.githubusercontent.com/darr/key_papers_in_deep_rl/HEAD/Key_Papers_in_Deep_RL/Model-Based_RL/Model_is_Learned/Sample-Efficient_Reinforcement_Learning_with_Stochastic_Ensemble_Value_Expansion_1807.01675.pdf) · [Author code](https://github.com/tensorflow/models/tree/v1.13.0/research/steve).
4. Danijar Hafner, Timothy Lillicrap, Jimmy Ba and Mohammad Norouzi, [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603), ICLR 2020. [Paper v3](https://raw.githubusercontent.com/FrancescoSpena/Dream-to-control/HEAD/paper_RL.pdf) · [Authors' λ-return](https://github.com/danijar/dreamer/blob/56d4d444dfd0582b0e79dab80aebbea74c0ce40d/tools.py#L316-L338).
5. Julian Schrittwieser et al., [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265). [Paper v2](https://raw.githubusercontent.com/ksang/paper-collections/HEAD/reinforcement%20learning/Schrittwieser%20et%20al.%20-%202020%20-%20Mastering%20Atari%2C%20Go%2C%20Chess%20and%20Shogi%20by%20Planning%20w.pdf) · [DeepMind's later Mctx backup implementation](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py#L248-L291).
6. Lara Scavuzzo, Feng Yang Chen, Didier Chételat, Maxime Gasse, Andrea Lodi, Neil Yorke-Smith and Karen Aardal, [Learning to Branch with Tree MDPs](https://proceedings.neurips.cc/paper_files/paper/2022/hash/756d74cd58592849c904421e3b2ec7a4-Abstract-Conference.html), NeurIPS 2022. [Author abstract](https://github.com/lascavana/lascavana.github.io/blob/490f61aae9ab3b4acfa85b887c71533f3094962c/_bibliography/papers.bib) · [Tree targets](https://github.com/lascavana/rl2branch/blob/798b1f9402a621c8eff68277430928c5609ab755/agent.py#L218-L227) · [Validation](https://github.com/lascavana/rl2branch/blob/798b1f9402a621c8eff68277430928c5609ab755/05_train_rl.py#L215-L235).
