# Where graph structure can help CutWorld

21 December 2026 · Design review at `22c50b1` · Saved Set Cover labels only

**Questions.** Does a branch affect nearby variables differently in its two children? How cheaply could the transition represent this? Where can the graph influence cut generation? Which change deserves the next experiment?

## Summary

- Start with **direction-specific messages through tight covering rows** if the [child-policy check](algorithmic-reasoning-child-decisions.md#decision-protocol) exposes a transition error. Keep the global update.
- In 103 matched sibling pairs the next strong-branching (SB) winner was nearby 39 times after fixing to zero and 8 times after fixing to one. Restricting both children to identical options gave 33 vs 8.
- For cuts, the existing zero-half separator already performs graph computations. The open question is whether fewer seed rows could achieve comparable bound progress at lower total cost.
- Evidence here describes expert labels and published results. No new model training, LP solves or performance claims.

## What the graph tells us about the next decision

Use the [saved pilot](../../results/sb_collect/) from the [product-SB collector](../../tools/collect_sb_product.py#L99-L136). For each parent fixing column $a$, take its other fractional candidates $P$. Define a candidate as **nearby** if it shares at least one tight parent covering row with $a$. This takes two edges in the bipartite graph. The [encoder input](../../bnb_wm/solver/neural_bnb.py#L505-L529) marks absolute slack below $10^{-4}$ as tight. The neighborhood is identical for both directions.

| Matched parents | Nearby share of P, mean | Nearby winner after fixing 0 | Nearby winner after fixing 1 | On identical options, 0 vs 1 |
|---|---:|---:|---:|---:|
| Easy, 89 | 17.5% | 34/89 | 7/89 | 28 vs 7 |
| Medium, 14 | 21.3% | 5/14 | 1/14 | 5 vs 1 |

For the unrestricted child winners, 35 pairs had a nearby winner only after fixing to zero, 4 only after fixing to one, 4 in both and 60 in neither. Some neighbors become integral. The last column recomputes each winner over $P$ intersected with **both** true child candidate sets. This isolates a ranking difference on shared options. That intersection is available only for analysis.

Locality has limits. On easy, neighbors accounted for a mean 22.1% of absolute LP movement over $P$ in the down child and 21.4% in the up child. On medium the shares were 23.9% and 23.4%. Most movement occurs outside this neighborhood. A hard local shortlist would discard most winners. The data cover **expanded siblings** in short expert prefixes from 20 easy and 5 medium instances. Paired observations share instances, medium is small, and the winner counts ignore margins. The pattern can also reflect costs, degrees or parent scores. It does not show that the existing GNN missed this information.

<details>
<summary>Reproduce with NumPy from the repository root</summary>

Each output row is one direction, zero first. Columns give nearby share of P, share of absolute movement, nearby share of child candidates, winner hit, tie count, nearby share of common options, restricted winner hit and restricted tie count. The last line counts down only, up only, both and neither.

```python
from pathlib import Path
import numpy as np
for tier, seed, n in [('easy',1000,20), ('medium',1100,5)]:
    pairs = []
    for k in range(n):
        f = Path('results/sb_collect',tier,f'traj_{tier}_{seed}_{k}.npz')
        with np.load(f,allow_pickle=True) as data:  # trusted pilot files only
            d = dict(data)
        for p,pid in enumerate(d['node_ids']):
            children = np.flatnonzero(d['parent_ids'] == pid)
            if len(children) != 2: continue
            a = d['branching_vars'][p]
            P = d['action_sets'][p]
            P = P[P != a]
            r,v = d['edge_indices'][p]
            rows = r[v == a]
            tight = rows[d['con_features'][p][rows,2] > .5]
            near = np.unique(v[np.isin(r,tight)])
            m = np.isin(P,near)
            x = d['var_features'][p][:,13].astype(float)
            common = P
            for i in children: common = np.intersect1d(common,d['action_sets'][i])
            assert len(common)
            pair = {}
            for i in children:
                C,s = d['action_sets'][i],d['sb_scores'][i]
                dx = abs(x[P]-d['var_features'][i][P,13])
                assert dx.sum() > 0
                wins = C[s == s.max()]
                keep = np.isin(C,common)
                restricted = C[keep][s[keep] == s[keep].max()]
                pair[d['branch_dirs'][i]] = [m.mean(),dx[m].sum()/dx.sum(),
                    np.isin(C,P[m]).mean(),np.isin(wins,P[m]).any(),len(wins),
                    np.isin(common,near).mean(),np.isin(restricted,near).any(),len(restricted)]
            pairs.append([pair[-1],pair[1]])
    y = np.array(pairs)
    print(tier,len(y), y.mean(0), y[:,:,[3,6]].sum(0))
    print('down only, up only, both, neither',np.bincount(
        (y[:,0,3]+2*y[:,1,3]).astype(int),minlength=4)[[1,2,3,0]])
```

</details>

## One graph update for dynamics

The [encoder](../../bnb_wm/model/encoder.py#L195-L249) returns column embeddings and a global state. The [transition](../../bnb_wm/model/dynamics.py#L98-L132) updates each column from its own embedding, the shared action embedding and predicted global state. Direction enters the [Transformer](../../bnb_wm/model/dynamics.py#L235-L263). A missing explicit input to the column update is **which tight rows connect that particular column to the selected one**.

A cheap first version follows directly from the binary covering LP. For parent slack $s_i=A_i x-1$ and fixing $x_a=b$, the slack before any other coordinate moves is

$$
\tilde s_i=s_i+A_{ia}(b-x_a).
$$

On a tight incident row, fixing to zero creates a deficit $x_a$. Fixing to one covers the entire row. This is exact before reoptimization. Which other variables move remains a prediction.

**Proposal.** For each other column, sum two messages over shared incident rows. One accumulates $\max(0,-\tilde s_i)$ for newly deficient rows. The other counts previously tight rows now covered by the fixing to one. Supply these scalars to the existing residual update, initialized with zero contribution. Keep the inherited candidate mask for this comparison, including candidates outside the neighborhood. Compute the messages once for a real parent and shortlisted actions using sparse incidence lists. Avoid a dense variable-by-variable graph. For a deeper imagined state, the original LP slack is stale. Restrict the proposal to one step.

Compare against the same child-policy loss without messages, and a cheap direct next-choice predictor given the same inputs. Keep a real-child readout as a diagnostic. Compare paired SB regret, invalid choices, swapped directions and elapsed time per parent. A strong next-choice result still needs a useful current-branch score. For imagined diving the slack calculation survives, but the target becomes feasible completion cost and success.

## Where cuts use the same graph

Consider three rows $x_1+x_2\ge1$, $x_2+x_3\ge1$, $x_3+x_1\ge1$ with unit costs. At the half-integral optimum, branching down on $x_1$ forces both neighbors to one. Branching up satisfies its two rows and leaves the third. Summing all three rows, halving and rounding yields $x_1+x_2+x_3\ge2$, closing the entire gap from 1.5 to 2 at this root. This illustrates two uses of the same incidence structure. A triangle in a row projection alone does not certify this inequality on a larger matrix.

- **Selection.** The [neural solver](../../bnb_wm/solver/neural_bnb.py#L634-L745) uses a Gomory pool and parameter-free attention weighted by row looseness and fractionality. On [easy roots](../../results/cut_opportunity/easy.md), top ten by violation closed 2.64% of the root gap vs 2.65% with the entire pool. A richer ranker has little room on that metric.
- **Generation.** The [classical solver](../../bnb_wm/solver/classical_bnb.py#L542-L574) runs [zero-half search](../../bnb_wm/solver/zerohalf.py#L105-L185). A seed row marks columns with odd incidence. Candidate rows collect LP mass from those columns. Adding a row flips parity on its support. For an odd row set $S$, violation is $(1-\sum_{i\in S}s_i-\sum_{j:\ d_j\ \mathrm{odd}}x_j)/2$, where $d_j$ counts selected rows containing column $j$. Low slack and parity cancellation both matter.
- **Proposal if cuts become the priority.** Keep parity, original coefficients, rounding, deduplication and violation checks exact. Use cached graph features to prioritize a smaller number of near-tight seed rows under a fixed time budget. Compare to the same number of seeds ordered by slack, the full current heuristic and no cuts. Charge feature extraction, separation, LP re-solves and subsequent LP overhead. The classical path currently has no free neural embeddings. A fresh GNN call may erase any saving.

The [130-instance easy test](../../results/cut_policy/easy.md) gives root zero-half a time ratio of 1.064 vs no cuts, with 95% interval [0.998, 1.135]. [Medium root progress](../../results/zerohalf/medium.md) averaged 0.27% of the gap to an incumbent reference. Establish that seed choice changes useful bound progress per second before training a scorer. Only solver-certified bounds and feasible solutions count.

## Papers and primary sources

| Source | Comparison and measured result | Implication |
|---|---|---|
| Strang et al., [PlanB&B](https://arxiv.org/pdf/2511.09219), arXiv v4, 2026 · [code](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/config/milp/model.py#L103-L157) | Directed variable → constraint → variable updates in a planner on four MILP families. Fig. 4, independent-set transfer, best planning time at 9 simulations matched the imitation baseline despite larger tree reductions at higher budgets. | Direct precedent for the graph path. The experiment does not isolate a two-scalar update. |
| Deza et al., [Learn2Aggregate](https://arxiv.org/pdf/2409.06559), arXiv 2024 | A GNN screens constraints for a CG separation MIP across five families. Tables 2 and 6, large Set Cover, reduced/full ratios 2.99 for final integrality gap closed and 0.66 for cumulative separation time. | Their comparator is expensive MIP separation. The ratios cannot be applied to our vectorized heuristic or total proof time. |
| Paulus et al., [Learning to Cut by Looking Ahead](https://proceedings.mlr.press/v162/paulus22a/paulus22a.pdf), ICML 2022 | Learn single-cut LP gains with a graph network. Table 1, 30 one-cut rounds, binary packing bound fulfillment 0.78 vs SCIP scoring 0.33. Plain packing reversed gap integral 26.30 vs 26.29, lower is better. | A stronger pool or family can matter more than ranking. |
| Li et al., [Learning to Configure Separators](https://arxiv.org/pdf/2311.05650), NeurIPS 2023 · [code](https://github.com/mit-wu-lab/learning-to-configure-separators) | Appendix A.6.5, their Set Cover study reports 88.6% relative time improvement over SCIP default by disabling all separators. Their instance-aware empirical predictor differed by less than 1% on the small training set. | Always include a no-cut baseline. |
| Zeng et al., [Beyond Local Selection](https://arxiv.org/pdf/2503.15847), arXiv 2025 | Graph representation of search history for cut selection. Tables 2–3, Set Cover reported times 5.79 s across the tree, 9.37 s at the root only, 10.33 s SCIP default and 13.85 s without cuts. | The ordering reverses across studies. Solver configuration, instances and available cuts limit transfer. |

Code availability beyond the two linked implementations was not verified. The papers motivate mechanisms. The sibling analysis and two-message proposal are specific to CutWorld.

**Decision rule.** Change one component at a time. Track fraction proved and time to proof including timeouts on easy, then incumbent quality and certified gap at equal budgets on larger tiers. Include all graph and reoptimization time. Fewer nodes or better imitation alone cannot justify deployment.
