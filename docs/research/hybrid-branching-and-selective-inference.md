# Hybrid branching and selective inference in CutWorld

23 December 2026 · Research and decision memo · Code at `cdf5f0f` · [Reproduction](fallback-evidence-2026-12-23.md) · [Companion on diving](imagined-diving-and-dynamics-objectives.md)

## Questions

1. What does the current solver actually use as its classical fallback?
2. Should we limit the candidates, the number of model calls or the computation per call?
3. Which published results transfer to Set Cover on a CPU?
4. What can job 016 establish, and what comparison would justify deployment?

## Summary

- **Keep two baselines.** Offline MF is most-fractional. The saved solver row named `mf` uses product pseudocosts updated from past LP solves. Treat them as separate competitors.
- **Limit calls before the encoder.** In the saved easy CPU runs, the median share of wall time spent encoding was 71.7%. Limiting the final choice to five candidates leaves that cost in place.
- **The cheap alternative is competitive.** On separate easy instances the v2 reranker reduced SB loss from 0.698 to 0.477. Highest objective cost among the same five reached 0.517. The neural advantage over cost was inconclusive.
- The smallest solver comparison makes one neural decision at the root and then hands control to the classical solver. Try a root-conditioned lightweight model only if the GNN adds useful information.
- Keep a failed offline comparison separate from a failed solver comparison. Either can occur without the other.

## Baseline correction before interpreting job 016

[Job 016](../../scripts/retrain_v3.sh#L47-L58) reuses fixed, policy-independent LP nodes, disjoint from the new training seeds. The [evaluator](../../tools/sb_imitation_eval.py#L195-L235) implements most-fractional (MF) by maximizing $\min(x_j,1-x_j)$ over fractional binary variables. It reports top-1, top-5, Spearman and relative product strong-branching (SB) loss. Its paths use MF for sampling. This is an imitation comparison under that state distribution.

The [benchmark row](../../configs/benchmark_rows.yaml#L28-L33) labeled `mf` instead passes `sb_init=0, eta=99` to the [classical solver](../../tools/run_benchmark.py#L143-L155). The mode string is misleading. With zero probes the [selector](../../bnb_wm/solver/classical_bnb.py#L401-L436) scores every candidate by [product pseudocost](../../bnb_wm/solver/classical_bnb.py#L102-L149), abbreviated PC here. The solver [updates both directional statistics](../../bnb_wm/solver/classical_bnb.py#L293-L308) from observed child LPs as they are processed. The reliability threshold does not disable updates.

With initial unit scores the product $x_j(1-x_j)$ induces the MF order. Later, ignoring the tiny gain floor, the product is $x_j(1-x_j)\psi^-_j\psi^+_j$. For example a candidate at 0.4 with pseudocost product 2 scores 0.48, ahead of one at 0.5 with product 1 scoring 0.25. MF makes the opposite choice.

This code path also exists at the [recorded classical revision](../../results/v3/easy_mf.meta.json) `f578e08`. All 30 [easy records](../../results/v3/easy_mf.jsonl) show positive PC evaluations and zero SB probes. Preserve the 30/30 solve result and correct its name. The [zero-half](../../tools/zerohalf_e2e.py#L31-L43) and [cut-mode](../../tools/cut_policy.py#L87-L96) tools use the same PC settings. Their within-study comparisons still hold for that rule. Check the generating revision and manifest for each older report row separately.

## What the published evidence supports

All paper links lead to original sources. See the [search and verification notes](fallback-evidence-2026-12-23.md#sources-and-scope). Times are comparisons **within** each paper. A dash means code availability was not independently verified.

| Primary research | Method and comparison | Finding that matters here | Code |
|---|---|---|---|
| Gasse et al., NeurIPS 2019, [Exact Combinatorial Optimization with Graph Convolutional Neural Networks](https://arxiv.org/pdf/1906.01629) | Bipartite GCNN imitates SB on four families, compared with ranking methods and reliability pseudocost branching (RPB). | Table 2, medium Set Cover. GCNN 42.48 s vs RPB 60.07 s. On easy the GCNN used 134 nodes vs 54 for RPB yet ran faster. Cost per decision matters in both directions. | [Release](https://github.com/ds4dm/learn2branch) |
| Gupta et al., NeurIPS 2020, [Hybrid Models for Learning to Branch](https://arxiv.org/pdf/2006.15212) | One GNN pass at the root modulates a small per-candidate network with current node features. Four families, CPU and GPU comparisons. | Table 4, medium Set Cover. CPU FiLM 63.75 s vs CPU GNN 242.15 s and RPB 94.65 s. FiLM used 1,131 nodes vs GNN 1,013. On big Set Cover it finished 26/60 vs RPB 27/60. Root feature reuse is a strong design precedent with limited transfer evidence. | [Release](https://github.com/pg2455/Hybrid-learn2branch) |
| Bayramoğlu, Nemhauser & Sahinidis, [Sparse Learning for Branching](https://arxiv.org/pdf/2604.00094), arXiv 2026 | Sparse quadratic SB regression against SCIP and CPU/GPU GNNs in four families. | Table 4a, medium Set Cover. Large-sample quadratic model 40 s, 2,337 nodes vs CPU GNN 125 s, 1,932 nodes and SCIP 60 s. Sparse code used the C API, GNN used Ecole/PyTorch. Implementation cost is part of this contrast. | — |
| Gupta et al., TMLR 2022, [Lookback for Learning to Branch](https://arxiv.org/pdf/2206.14987) | Conditional parent-to-child regularization and target smoothing vs a GCNN across four families. | Table 2, big Set Cover. GNN-PAT solved 95 vs 92, reported time 581.91 vs 646.03. Supports using parent information selectively. Repeating the parent's second choice unconditionally is a different strategy. | [Release](https://github.com/pg2455/lookback-learn2branch) |
| Strang et al., [Influence Branching](https://arxiv.org/pdf/2510.04273), arXiv 2025 | Graph rule through depth $k$, then default SCIP. Tune the rule and depth over related MIP competition instances. | Tables 2–3, objective series 2. The best fixed configuration used depth 5, and some configurations scored worse than default. Their metric combines runtime, gap and feasibility. No universal depth follows. | — |
| Balcan et al., ICML 2018, [Learning to Branch](https://proceedings.mlr.press/v80/balcan18a.html) · [full analysis](https://arxiv.org/pdf/1803.10150) | Theory and experiments on mixtures of branching scores, including auctions, clustering and facility location. | Theorem 3.1 and experiments. Tree size is sensitive to score weights. A weight near one worked well on several domains and produced trees three times as large as the tuned choice on arbitrary auctions. A fixed 80% fractionality blend needs validation. | — |
| Strang et al., [PlanB&B](https://arxiv.org/pdf/2511.09219), arXiv v4, 2026 | Learned two-child dynamics, tree planning and a policy that also works alone. Compared to imitation and RL across four families. | Fig. 4, independent-set transfer. Planning reduced nodes by up to about 50%, but best time at nine simulations matched the imitation baseline. A compute budget is a first-class parameter. | [Release](https://github.com/abfariah/planbb) |
| Khalil et al., IJCAI 2017, [Learning to Run Heuristics in Tree Search](https://www.ijcai.org/proceedings/2017/0092.pdf) | Cheap logistic classifiers decide whether to run individual primal heuristics. Compared with SCIP defaults on MIPLIB 2010 and GISP. | Table 4, MIPLIB. Authors report 6% lower primal integral and 22% improvement in time to first incumbent. This is direct evidence for selective heuristic calls. Transferring it to branch decisions is a hypothesis. | — |
| Mozannar & Sontag, ICML 2020, [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b/mozannar20b.pdf) | Joint prediction and referral vs confidence thresholding and a learned expert model. Classification, including CIFAR-10. | Fig. 2a reports higher combined accuracy than confidence-based referral. Predict the incremental benefit of the expensive decision. Their supervised setting has no changing B&B frontier. | [Release](https://github.com/clinicalml/learn-to-defer) |

[SCIP 9.2 reliability branching](https://github.com/scipopt/scip/blob/v920/src/scip/branch_relpscost.c#L980-L1020) is a useful engineering reference for spending probes according to evidence. CutWorld's PC-only row and its bounded SB variants are separate implementations.

## Three different meanings of hybrid

| Choice | What it saves | Main risk |
|---|---|---|
| Restrict to five MF candidates, then rerank | Candidate-dependent scoring or lookahead | Most of the GNN bill remains. The true winner may be outside the five. |
| Invoke the GNN only at selected nodes | Entire model calls, if the check runs before encoding | An overly aggressive gate can skip decisions that matter. |
| Reuse a root embedding plus cheap current features | Repeated message passing | Root context goes stale. Local bounds, LP values, reduced costs and pseudocosts still need refreshing. |

### What the saved data can tell us

[Recomputed](fallback-evidence-2026-12-23.md#branching-and-time) with equal weight per instance. The loss is $1-SB(j)/\max_i SB(i)$ against the full candidate pool. The last two columns use true scores after the fact. The oracle column is the **minimum** possible loss under this restriction.

| Cached sample | MF | Highest cost in five | Joint v2 in five | Oracle in five | Winner in five |
|---|---:|---:|---:|---:|---:|
| Easy, 50 instances | .661 | .461 | .418 | .324 | 21.9% |
| Medium, 20 | .576 | .366 | .321 | .263 | 23.8% |
| Replication easy, 20 | .698 | .517 | .477 | .397 | 14.3% |
| Replication medium, 10 | .543 | .407 | .379 | .247 | 20.0% |

The shortlist can remove catastrophic mistakes and simultaneously prevent most exact matches. On the separate easy sample, the [paired joint-v2 minus cost difference](../../results/sb_eval/replication/reranking.json) was −0.040 with adjusted $p=0.161$. A gain over MF alone would not establish a neural contribution. These caches have already informed the design. Reserve different instance seeds for confirmation.

**What if we spend the entire model budget at the root?** At depth zero only, the same five-way reranker shows a larger descriptive advantage over cost than the all-node average. Lower loss is better.

| Sample | MF | Highest cost in five | Joint v2 in five | Joint v2 wins / ties / losses vs cost |
|---|---:|---:|---:|---:|
| Easy | .678 | .496 | .408 | 19 / 24 / 7 |
| Medium | .608 | .483 | .361 | 10 / 8 / 2 |
| Replication easy | .666 | .624 | .518 | 6 / 13 / 1 |
| Replication medium | .549 | .532 | .406 | 6 / 2 / 2 |

Across 100 roots that gives 41 wins, 47 ties and 12 losses. This is an exploratory subgroup chosen after inspecting saved data. Ties refer to loss, which need not imply the same decision. The goal is to test the least expensive intervention on independent instances, with **no assumption** that a better root SB decision shortens the tree.

### Where to put the gate

The [saved CPU run](../../results/v3/easy_joint.meta.json) under `results/v3` used **joint v2**. Across all 30 easy instances including timeouts, the median within-run encoding share was 71.7%, and the median recorded model share was 83.4%. Median per-call encoding was 20.38 ms, branch handling 3.49 ms and LP time per LP solve 2.49 ms. The classical PC run used a median 3.80 ms of total wall time per LP. These are separate medians from different trajectories. They do not estimate a causal speedup or the lab GPU cost.

- [Encoding](../../bnb_wm/solver/neural_bnb.py#L275-L303) precedes branch selection. A gate in [`_select_branch_var`](../../bnb_wm/solver/neural_bnb.py#L976-L1019) is already too late to save it. The existing confidence gate skips lookahead after scoring.
- Even policy mode [appends both history tokens](../../bnb_wm/solver/neural_bnb.py#L1074-L1087) through a dynamics call. With bound ordering, no cuts, no rollout, no neural pruning and no other history consumer, a policy-only path can omit this work. Verify identical choices before measuring speed. Skipping a history update when a later module consumes it requires a separate design.
- Use the classical loop as the common host for the fallback. Update PC from **all** actual children including those created by neural decisions. Enforce the call budget before constructing neural inputs. All runs need identical child ordering, tie-breaking, primal heuristics, cuts and stop rules.

A first-order screening calculation with baseline work $N$, cost $c$ per unit, hybrid work $N'$, $q$ calls of incremental cost $g$ and total gate overhead $H$ is

$$
(N-N')c > qg + H .
$$

At the historical medians, 16 extra encodings alone cost about 0.326 seconds, equivalent to roughly 86 classical LPs at the observed all-in rate. Re-estimate on the target machine. Branching changes LP difficulty and the incumbent path, so final comparisons must use actual wall time.

### What a selective gate would have to learn

For an easy problem, define $Y$ as wall time remaining up to a common deadline. Include the competing inference costs. At a sampled search frontier compare two continuations, changing only the first branch decision. The target for the gate is

$$
D = Y_{\rm PC} - Y_{\rm neural}.
$$

With cheap observable features $f$, invoking the model pays in expectation when $E[D \mid f]$ exceeds any remaining cost of the gate. A fixed budget also puts an opportunity cost on using one of the remaining calls. If the fallback and the model would pick the same variable, the expensive call generally loses its inference time. Disagreement alone does not tell us which continuation wins. On medium use the difference in gap integrals through a common deadline, so the penalty for inference is already in the outcome. Avoid mixing seconds with percentage points.

This is a proposed **one-decision** experiment. Pair the frontier, incumbent, pseudocosts, LP basis, open nodes, random state and continuation policy. A single logged path cannot identify both outcomes. The gate itself changes later frontiers, so always validate a repeated-call policy end to end. Begin at the root where the state is easy to reproduce.

## Decision after 016

1. **Check the artifacts.** Confirm the per-tier JSON lists v3 Phase 1, joint, no-dynamics and joint v2 with distinct paths and hashes. The [wrapper](../../scripts/retrain_v3.sh#L47-L60) skips missing v3 files and pipes evaluation through `tail` without `pipefail`. A zero exit status alone is insufficient. Use paths because the joint checkpoints have similar names. Inspect paired loss, top-1, shortlist regret vs cost and performance by root, best-bound and dive nodes. These strata are exploratory.
2. **Pick one policy on validation instances.** If the full policy has good relative SB loss, keep its full choice set. If only the five-way ranker beats cost, use that restriction with its cost-only twin. If both fail, keep PC for search and pursue the independent dive test. Do not optimize a threshold on the confirmation set.
3. **Smallest wall-time comparison.** Include pure MF implemented directly in the same classical loop, existing PC, the chosen cheap alternative, root-only v3 then PC, and policy everywhere as the cost reference. For a restricted policy, the cheap twin chooses highest cost among the same five at the same nodes, then PC. Keep SB-4 as a practical stronger check and SCIP as an external reference. A root-only run tests early influence. It is different from caching a root embedding for every decision.
4. **Only expand after a positive signal.** If early neural decisions help but full inference is too costly, validate one small prefix cap on branching calls, including root. Compare to the same number of calls placed randomly. If needed later, route on cheap pre-encoding features such as depth, PC observation counts, normalized top-two PC margin and disagreement with MF. A small margin alone can mean the decision barely matters. Learn the gate only from paired continuation outcomes with inference charged, using held-out instances. SB disagreement is at most a screening proxy.
5. **Distill only useful information.** Compare a small current-feature scorer trained on product SB with the same scorer plus cached root features, and only then add a teacher loss if the teacher beats that student. Log feature construction, cache memory and every model call. The literature does not require a second GNN.

Keep a separate confirmation set with fixed seeds, budgets and hardware. On easy report fraction proved, time to proof with censoring or capped time alongside solve rate, and node/LP counts. On medium at 300 s report incumbent gap to a declared reference, certified gap and their integrals. Use paired instance-level intervals and repeat training seeds before generalizing the 014 vs 015 contrast. The offline winner can still lose in elapsed time.
