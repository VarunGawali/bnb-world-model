# What must CutWorld remember after a branch?

21 December 2026 · Research review and descriptive analysis of saved Set Cover labels at `dfcf33e`. No new training, LP solves or model evaluations.

## Questions

1. Which part of a child LP state changes the next decision?
2. What transfers from neural algorithmic reasoning and decision-relevant state abstraction?
3. When should the graph, order of fixings or wider search tree matter?
4. What is the smallest experiment that could justify paying for dynamics?

## Summary

- **Learn how the next choice changes with the direction of a fixing.** On 94 of 103 recorded sibling pairs the best next strong-branching (SB) choices were disjoint. A common ranking with the same mask and tie-break cannot choose optimally for both.
- Retaining the parent's fractional variables except the selected one kept a child winner on 344/345 edges. Simply taking the parent's next choice won on 98/345. Ranking within that list is the first question to investigate.
- Use the existing policy as a fixed reader of an imagined child. Teach the transition to reproduce the child's preference distribution with one auxiliary loss. Start with the existing architecture.
- This tests **next-decision fidelity**. Choosing the **current** branch still requires a useful comparison of both children's consequences. Better SB imitation alone establishes neither faster proofs nor better incumbents.
- Keep inference policy-only until the measured benefit exceeds the cost. Treat graph propagation as a conditional follow-up and order consistency as a diagnostic.

## What the saved labels reveal

The [collector](../../tools/collect_sb_product.py#L77-L156) probes both directions of every fractional candidate, branches on the maximum product and expands queued nodes by best bound. The [label convention](../../tools/sb_imitation_eval.py) for binary Set Cover uses the nonnegative child LP bound increase in each direction, substitutes the current cutoff for an infeasible LP objective and floors each gain at $10^{-6}$ before multiplication. Higher is better. **Two distinct questions** arise at parent $p$ after branching on $a$.

- How good was $a$ compared with other choices at $p$? The parent's two gains per candidate answer a local proxy for this.
- After fixing $a$ down or up, which variable should we choose **next**? Each expanded child's own vector of SB products answers this. It requires another level of labels.

I matched IDs within each [pilot file](../../results/sb_collect/), seed 1000 for easy and 1100 for medium. Let $P$ be the parent candidates minus $a$, and $C$ the true child candidates. Winners include all exact ties. The runner-up is the first stored maximizer over $P$ using **parent** scores. Allowing all tied runners-up gives identical hit counts here.

| Measure | Easy, 20 instances | Medium, 5 instances |
|---|---:|---:|
| Recorded parent → child edges | 300 | 45 |
| Mean fraction of true candidates retained, $\lvert P\cap C\rvert/\lvert C\rvert$ | 88.16% | 88.75% |
| Mean fraction of retained list still fractional, $\lvert P\cap C\rvert/\lvert P\rvert$ | 86.61% | 88.45% |
| $P$ contains at least one true winner | 299/300 | 45/45 |
| Parent runner-up still fractional | 290/300 | 45/45 |
| Parent runner-up still a winner | 81/300 | 17/45 |
| Mean relative product loss of that choice, zero credit if absent | 31.11% | 15.28% |
| Newly fractional columns sharing **no** original row with $a$ | 1,129/2,727 | 105/762 |
| Both siblings recorded, no shared winner | 82/89 | 12/14 |
| Mean advantage of separate over common oracle choices from $P$ | 16.78 points | 11.96 points |

**How much does direction matter beyond ties?** For child $d$, let $q_d(j)$ be its SB product divided by its best product, or zero when $j$ is absent. On each sibling pair compare an oracle allowed to select separately with one forced to make a common choice.

$$
D = \tfrac12\left(\max_{j\in P}q_-(j)+\max_{j\in P}q_+(j)\right)
  - \max_{j\in P}\tfrac12\left(q_-(j)+q_+(j)\right).
$$

The last row is $100$ times mean $D$. Both oracles see both true score vectors. This isolates the price of one shared choice under the rollout's inherited mask. It says nothing about how much of the difference can be predicted from the parent. CutWorld **already takes direction as input**. Compare correct and swapped directions before concluding it ignores that input.

These are edge or pair averages from short expert prefixes. Only expanded, still-branchable children appear. The numbers exclude pruned children, unexpanded alternatives and descendants of most nonexpert actions. Siblings and repeated observations within one instance are dependent. Zero credit is a diagnostic convention for an unavailable variable. A real solver must choose a valid one. These percentages are **not solver gaps**, and the high winner coverage cannot establish that masks are harmless for longer rollouts, value pooling or dives.

<details>
<summary>Reproduce the table from the repository root with Python and NumPy</summary>

The output gives file and edge counts, then means and sums in this order — recall, precision, winner retained, runner-up retained, runner-up wins, any tied runner-up wins, runner-up loss, entries, entries outside shared rows. The final fields give pair count, sums and means of disjointness and $D$.

```python
from pathlib import Path
import numpy as np
for tier, seed, count in [("easy", 1000, 20), ("medium", 1100, 5)]:
    rows, pairs = [], []
    folder = Path("results/sb_collect", tier)
    files = [folder / f"traj_{tier}_{seed}_{k}.npz" for k in range(count)]
    for f in files:
        with np.load(f, allow_pickle=True) as data:  # trusted project files only
            d = dict(data)
        by_id = {n:i for i,n in enumerate(d["node_ids"])}
        seen = {}
        def scores(i):
            return dict(zip(d["action_sets"][i], d["sb_scores"][i]))
        def winners(x):
            best = max(x.values())
            return {j for j in x if x[j] == best}
        for i,pid in enumerate(d["parent_ids"]):
            if pid == -1: continue
            p = by_id[pid]
            old, new = scores(p), scores(i)
            a = d["branching_vars"][p]
            assert a in winners(old) and a not in new and max(new.values()) > 0
            del old[a]
            P, C = set(old), set(new)
            top = winners(new)
            j = max(old, key=old.get)  # first in stored order on ties
            r,v = d["edge_indices"][p]
            adjacent = set(v[np.isin(r, r[v == a])])
            rows.append([len(P & C)/len(C), len(P & C)/len(P), bool(top & P),
                         j in C, j in top, bool(top & winners(old)),
                         1 - new.get(j,0)/max(new.values()), len(C-P), len(C-P-adjacent)])
            if pid in seen:
                direction, other = seen[pid]
                assert direction == -d["branch_dirs"][i]
                def q(x,j):
                    return x.get(j,0)/max(x.values())
                same = max((q(new,k)+q(other,k))/2 for k in P)
                separate = sum(max(q(x,k) for k in P) for x in (new,other))/2
                pairs.append([top.isdisjoint(winners(other)), separate - same])
            seen[pid] = d["branch_dirs"][i], new
    print(tier, len(files), len(rows), np.mean(rows,0), np.sum(rows,0), len(pairs), np.sum(pairs,0), np.mean(pairs,0))
```

</details>

## Papers and primary sources

I searched the arXiv index for neural algorithmic reasoning, algorithm hints, linear optimization, learning to branch and commutativity. I read primary papers and checked relevant author implementations. Google Scholar returned HTTP 403, so this is a targeted review using arXiv, proceedings and publisher sources. Entries marked arXiv identify the version consulted without claiming a publication venue. A dash means I did not verify a code release.

### Closest evidence for the design

| Paper and source | Task and comparison | What the authors measured | Code |
|---|---|---|---|
| He & Vitercik, ICML 2025, [Primal-Dual Neural Algorithmic Reasoning](https://arxiv.org/pdf/2505.24067) | Bipartite primal/dual updates with algorithm traces and optimal labels on cover and hitting-set problems. Compare removing either signal. | Table 1, minimum Set Cover at size 1,024 after training at 16. Model weight / approximation-algorithm weight was 0.913 vs 1.006 without traces and 0.975 without optimum supervision. **The denominator is an approximation.** The Gurobi warm-start experiment in Table 4 is vertex cover. | [PDNAR](https://github.com/dransyhe/pdnar) |
| Gupta et al., TMLR 2022, [Lookback for Learning to Branch](https://arxiv.org/pdf/2206.14987) | Four MILP families. Smooth expert targets and use parent preferences when the lookback condition holds. Compare GNN and solver rules. | §4.2 and Table 2. On Big Set Cover, GNN-PAT solved 95 vs 92 for GNN, reported Time 581.91 vs 646.03, nodes on commonly solved instances 304 vs 293. Their regularizer is conditional. Our pilot uses its own HiGHS score and collection protocol. | [Lookback](https://github.com/pg2455/lookback-learn2branch) |
| Strang et al., [Planning in Branch-and-Bound](https://arxiv.org/pdf/2511.09219), arXiv v4, 2026 | Two directed graph updates, subtree policy/value and node branchability on four MILP families. Compare imitation, RL and SCIP. | Fig. 7 on auctions attributes planning gains to predicting whether a node can branch. Latent consistency had little final impact there. Fig. 4 on independent-set transfer reports best planning time at 9 simulations matching IL★ despite larger tree reductions at higher budgets. Node closure differs from predicting which columns remain fractional. | [Transition](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/config/milp/model.py#L103-L157) |
| Qian, Chételat & Morris, AISTATS 2024, [Exploring the Power of Graph Neural Networks in Solving Linear Optimization Problems](https://proceedings.mlr.press/v238/qian24a.html) | Imitate interior-point iterates on four families of LP relaxations. Compare tripartite and bipartite representations. | Table 1, large Set Cover, GEN objective gap 0.629% vs 15.170%. Constraint violation is measured separately. This is approximate LP solving, a different task from predicting the reoptimized child of a warm-started simplex solve. | [IPM-MPNN](https://github.com/chendiqian/IPM_MPNN) |
| Scavuzzo et al., NeurIPS 2022, [Learning to Branch with Tree MDPs](https://arxiv.org/pdf/2205.11107) | Tree returns vs sequential RL, imitation and SCIP on five MILP families. | Table 1, Set Cover test tree size 190.8 for tree RL with DFS vs 196.3 for sequential RL, 51.8 for imitation and 10.7 for SCIP default. The tested objective and node-selection conditions matter. | [rl2branch](https://github.com/lascavana/rl2branch) |

### Which parts of the state to supervise

| Paper and source | Task and comparison | Result and boundary | Code |
|---|---|---|---|
| Veličković et al., ICLR 2020, [Neural Execution of Graph Algorithms](https://arxiv.org/pdf/1910.10593) | Learn reachability and shortest-path updates on graphs of 20 nodes. | Table 2, last-step predecessor accuracy on 100 nodes 88.79% with MPNN-max vs 78.84% for no-algo. That comparison changes the supervision package. A shortest-path update does not describe an LP pivot. | — |
| Bevilacqua et al., ICML 2023, [Neural Algorithmic Reasoning with Causal Regularisation](https://proceedings.mlr.press/v202/bevilacqua23a.html) | Hint-ReLIC vs no hints on graph algorithms. | Table 2, out-of-distribution micro-F1 on Dijkstra 97.74% vs 95.01%, BFS 99.00% vs 99.89%. Auxiliary traces can help selectively. | — |
| Najafgholizadeh & Afsharchi, [Fitting Every Hint Is Not Enough](https://arxiv.org/pdf/2610.14982), arXiv 2026 | Stress-test recurrent BFS on deep graphs, varying inputs and aggregation. | Table 1 and abstract. With one GRU setup, 6/23 seeds prematurely predicted reachability under full backpropagation vs 0/23 with detachment. Other updates still failed. Test size and depth shifts separately. | — |
| Sánchez-González et al., ICML 2020, [Learning to Simulate Complex Physics with Graph Networks](https://arxiv.org/pdf/2002.09405) | Particle rollouts, varying message-passing depth and training noise. | Fig. 4, more message steps improved single-step and rollout errors on Goop at linear compute cost. This motivates measuring propagation radius, with no guarantee for LP reoptimization. | [GNS](https://github.com/google-deepmind/deepmind-research/tree/master/learning_to_simulate) |
| Gelada et al., ICML 2019, [DeepMDP](https://proceedings.mlr.press/v97/gelada19a/gelada19a.pdf) | Learn rewards and latent successor distributions. Compare auxiliary tasks and C51 on Atari. | §7, Figs. 2–3 report suite-level improvements. Their representation guarantees require assumptions on the MDP, losses and regularity. SB rank agreement gives no such guarantee. | — |
| Grimm et al., NeurIPS 2020, [The Value Equivalence Principle](https://arxiv.org/pdf/2011.03506) | Compare models by Bellman updates on selected policies and functions. Restricted models vs maximum likelihood on Four Rooms, Catch and Cart-Pole. | Figs. 3–4 show planning gains under model restrictions. Enlarging the probe class tightens equivalence. Agreement on one decoder alone is a task-specific check. | — |
| Schrittwieser et al., Nature 2020, [MuZero](https://www.nature.com/articles/s41586-020-03051-4) | Train policy, value and reward on unrolled latents. Compare with AlphaZero and Atari agents. | Reported comparable board-game performance to AlphaZero and record Atari results at publication. We borrow policy supervision **after** a transition. The games provide no estimate of acceptable MILP inference cost. | — |

### Search context and action order

| Paper and source | Task and comparison | Result and boundary | Code |
|---|---|---|---|
| Zarpellon et al., AAAI 2021, [Parameterizing Branch-and-Bound Search Trees](https://arxiv.org/pdf/2002.05120) | Condition candidate scoring on tree statistics on heterogeneous MILPs. | §4.1, best TreeGate used about 27% fewer test nodes than best NoTree. This comparison concerns branch decisions and leaves next-state accuracy open. | — |
| Liu et al., [Sequence-Structured Decision Learning for Branch-and-Bound](https://arxiv.org/pdf/2610.14835), arXiv 2026 | Encode global search events for branching and node selection across four families. | Table 3, Set Cover time/nodes 2.81/28.62 vs 3.51/31.94 without sequence context in the branch head. Other components remain. No isolated evidence for a history buffer in a transition model. | — |
| Caselles-Dupré et al., [Sensory Commutativity of Action Sequences](https://arxiv.org/pdf/2002.05630), arXiv v3, 2021 | Compare observations after swapping actions in simulation against naive and prediction-error probes. | Fig. 4, the order test distinguished degrees of freedom that the alternatives conflated. The useful analogy is specifying the observable that should agree. The MILP invariant below follows directly from intersecting bounds. | — |
| Zhou, Wang & Li, [Branching Strategies Based on Subgraph GNNs](https://arxiv.org/pdf/2512.09355), arXiv 2025 | Compare anchored subgraphs with ordinary message passing and heuristics across four MILP families. | Table 3, medium Set Cover, score-trained subgraph model 373.4 vs 15.27 for ordinary message passing in the time column. High dispersion and different tree sizes preclude treating this as a universal inference-cost ratio. | — |

## Relevance to CutWorld

**What carries over from Dijkstra and dynamic programming?** Teach a repeatable operation with inspectable intermediate outputs. Fixing a column is known exactly. Solving the new LP couples columns through constraints, potentially across many rows. A priority queue can order search, but reordering nodes does not compute the LP response. In proof search both child regions must be accounted for, subject to valid pruning. A single shortest path would answer a different question.

**What should a state remember?**

| Information | Treatment and reason |
|---|---|
| Local bounds, fixing direction, active rows and cut scope | Carry exactly. For binary covering, update residual row requirements and available columns deterministically. The [live encoder](../../bnb_wm/solver/neural_bnb.py#L471-L524) accepts local bounds but leaves feature columns 17/18 at 0/1. Basis flags and LP values may correlate with fixings, yet a free zero and a fixed zero are different. Reconstruct these bounds from ancestry for this pilot before considering a feature change. Changing feature semantics requires matching train and inference paths. |
| Which variables become preferable after reoptimization | Learn from sibling-specific labels. The [Transformer](../../bnb_wm/model/dynamics.py#L235-L263) consumes direction. The [variable update](../../bnb_wm/model/dynamics.py#L98-L132) gets each column embedding and shared action and predicted global state, with no explicit new incidence pass or selected-column flag. The encoder may already contain sufficient graph information. |
| Incumbent, frontier, basis and timing | Relevant for closure, scheduling and expected remaining work. Keep them separate from the mathematical subproblem. A history of all previously expanded nodes is costly and can encode incidental traversal order. |

**Action order.** For two compatible fixed values, the common relaxation after both restrictions is $F \cap B_i \cap B_j = F \cap B_j \cap B_i$ if all other bounds and rows are identical. Hence the exact optimal objective or infeasibility agrees. The optimal face can contain different returned solutions. Bases, fractional candidates, runtimes and cut histories may differ. Even the second action can cease to be a valid fractional branch. Use a swap only when both paths are legal, or explicitly call it a controlled fixing experiment. Check agreement of exact bounds and predicted **final objective** under those conditions. Do not force equal intermediate scores, full latent vectors or sequential LP gains. The pilot's one expert action per parent does not provide matched alternative orders.

**Why the distinction matters now.** Existing joint v2 global latent MSE divided by copying is [0.645 on easy/medium](../../results/jobs/008-alignment-breakdown/easy_medium.json) and [11.02 on hard](../../results/jobs/008-alignment-breakdown/hard.json). Separately, [99 easy parents](../../results/lookahead_scoring/rescore_linear.md) give pooled vs within-parent correlations with log work of 0.699 vs 0.043 for size and 0.700 vs 0.033 for cost-to-go on **real** children. A better transition cannot by itself fix how those heads rank observed states. These are different datasets and objectives. Neither is a measurement of the new proposal.

## One proposed change

First check that a product-SB policy on real child graphs can actually beat copying the parent policy. If so, use **one training-only loss on the policy read from the predicted child**. This combines intermediate supervision from algorithmic reasoning with a decision-specific test of the representation. It does not establish a Markov abstraction or value equivalence.

1. Start from the [v3 Phase 3 protocol](../../scripts/retrain_v3.sh#L32-L45). Freeze the product-SB encoder and policy, keeping gradients through the policy into the predicted embeddings. An optimizer that updates the reader can hide transition errors. Freeze dropout during the read.
2. Use the parent's chosen column, its pre-branch state and history, and the child's incoming direction. Join on IDs. Form $P$ at the parent, exactly as in [rollout](../../bnb_wm/model/world_model.py#L360-L441). For training labels only, let $s_d(j)$ be the child's product on $P\cap C_d$ and zero on the rest of $P$. Skip and count examples with no attainable positive target or fewer than two options. Never pass the child LP, true child mask, sibling outcomes or final incumbent as input.
3. Predict $(\hat z_d,\hat h_d)$ once. Let $\ell_d(j)$ be the [existing policy logit](../../bnb_wm/model/world_model.py#L263-L297) on those embeddings. With $t_d(j)=s_d(j)/\sum_{k\in P}s_d(k)$, add

$$
L = L_{\mathrm{dyn}}+\lambda\,\operatorname{mean}_{p,d}
\left[-\sum_{j\in P} t_d(j)\log\operatorname{softmax}_{P}(\ell_d)_j\right].
$$

This soft target preserves product order and ties, gives unavailable choices zero mass and avoids forcing an arbitrary winner when scores are close. Uniform or nearly uniform products convey little ranking information. Report those cases and separate invalid selections from ranking errors. Average distinct edges within parent and parents within instance to avoid overweighting repeated path prefixes. Fix the weight on validation data before testing against $\lambda=0$.

The [real-state policy loss](../../bnb_wm/training/losses.py#L70-L85) already supports soft SB labels. The [current dynamics loss](../../bnb_wm/training/trainer.py#L570-L635) covers latent reconstruction, optional overshooting, bound and gain. The [raw path loader](../../bnb_wm/data/datasets.py#L1010-L1048) would need to carry child score vectors aligned by column ID. Its [random reconstruction subset](../../bnb_wm/data/datasets.py#L1121-L1136) can omit the best candidates. Gather **all of $P$** for this read, leaving the random subset for reconstruction. This is a proposal, with no change to the current training queue.

## Decision protocol

| Question | Smallest comparison and stopping rule |
|---|---|
| Can the decoder read the signal? | On unseen instances compare parent-policy copy, current one-step imagination and real-child policy using identical $P$. Report mean $1-q_d(\hat j)$, invalid-choice rate and tie-aware wins. Repeat on $P\cap C_d$ as an oracle-mask diagnostic to isolate ranking. If real children add no information to this reader, fix imitation or inputs first. |
| Does direction help? | Hold the parent, selected column, history and mask fixed. Exchange the two predicted children before scoring against true labels. Report swapped minus correct regret on recorded pairs, and how often both decisions are correct. A positive difference indicates useful direction information. Compare the proposed loss with unchanged dynamics and a cheap direct predictor using the same parent and direction. Use instance-level paired intervals, with hard and deeper nodes separate. |
| Does the learned state help the current branch? | A successful next-choice probe still cannot compare competing actions at the parent. For that use matched, two-direction **work** labels under a declared continuation and cutoff, as in the [backup review](tree-value-backups.md#decision-protocol). The collector has counterfactual LP gains but no full subtree work for all candidates. A censored prefix size cannot supply it. Require real-child ranking to beat the parent policy before substituting imagined children. |
| Does it pay in the solver? | A frozen policy is unchanged. Only a separately tested joint or distilled policy can claim training-only gains at inference. For online lookahead charge all neural calls. Compare to the same policy without lookahead and most-fractional under identical solver settings. On solvable cases report proof fraction and time to proof with timeouts retained. At fixed budgets report time to first feasible solution, incumbent gap to a declared reference, certified gap and gap over time. Pair by instance, account for seeds within instance, and separate failures to find a solution. |

**When to change architecture.** Only if the real-state reader works and the transition still lags, try one selected-column → incident-row → column residual using cached graph features, as in PlanB&B. Keep the global route. The newly fractional columns outside the affected rows show that a strict local mask can miss changes. They do not identify how many message-passing steps a trained encoder needs. Defer deeper search, global tree attention and additional consistency losses.

**Scope.** For imagined diving the useful target would be the cost and success of a named feasible completion procedure. A two-child SB label cannot measure that. For cutting planes the added rows change the relaxation. No claim here transfers to cut selection. Only the solver certifies infeasibility, valid bounds and optimality.
