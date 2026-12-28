# Can LP observations keep a branching policy usable between graph encodings?

Research handoff · 2026-12-29 · branch claude/pensive-ramanujan-9z4hey · evidence snapshot c02903c

## Recommendation

- Proceed with designing a small CPU correction study. Before collecting, save entire parent paths and child observations. Phase A saved decisions and probe scores, insufficient inputs for training or replaying new heads alone. No training or solver runs were launched for this review.
- At four steps even perfect retrospective selection between the current copy and dynamics choices recovers only **36.3%** of the PC-0 to fresh-policy regret gap. To reach 50%, allow the corrector to change the ranking over the full fractional set.
- Start with the same row-wise residual correction on copied and predicted variable states. Include a cheap direct score predictor. The most important control uses cached graph context and current LP features, as in Gupta et al.
- Test one step for diagnosis, four for the proposed screen and at least eight for deployability. The measured cost of refreshing every four steps already exceeds the estimated budget before adding correction.
- The prospective contribution is an action-conditioned, recursively updated variable state corrected by actual LP measurements that retains branching quality at lower total cost. The individual ingredients have prior art. Evidence for the combined claim is pending.

## Evidence and a new upper bound

Sources in this tree are [project state](../../docs/PROJECT_STATE.md#L613), [registered design](../../results/latent_prop/preregistration.md), [Phase A](../../results/latent_prop/offline_medium_analysis.txt) and [supplement](../../results/latent_prop/supp_medium_analysis.txt). These final results supersede the task's smoke sample. Full v3 gained 1.16 points of initial-gap closure over depth six at 1,000 nodes but took 411 versus 87 seconds. Phase A failed. On ten medium instances, 8,830 deep nodes and 880 all-candidate probes, four-step cosine improved from 0.984 to 0.989 while top-choice agreement fell from 8.3% to 7.0%. Fresh variable rows with predicted global state preserve about 98% agreement. The reverse swap performs poorly. This localizes the failure for this head. A nearly insensitive head could tolerate a poor global prediction, so also try frozen ancestor z with real rows before attributing success to z dynamics.

The high-margin quartile still has one-step dynamics regret 0.358 versus fresh 0.090. Shallow nodes also fail. Neither near ties nor depth shift alone explains this. Centred score error predicts disagreement better than cosine here (AUC 0.695 vs 0.645), but both require a teacher. Neither is a deployable refresh trigger. The missing causal signal could be the LP response, the learned transition, or omitted graph information. Isolation alone cannot distinguish them.

I reanalysed [saved probes](../../results/latent_prop/offline_medium.jsonl) using the [existing regret convention](../../tools/latent_prop_analyze.py#L15). Entries are means over instances, each weighted equally. The oracle knows both exact SB scores after taking the two proposed argmaxes. It is a bound only for choosing between those two actions on those nodes.

| Steps | Copy regret | Dynamics regret | Choices differ | Oracle regret | Oracle recovery |
|---:|---:|---:|---:|---:|---:|
| 1 | .328 | .320 | 54.0% | .257 | 68.5% |
| 2 | .401 | .389 | 64.0% | .304 | 54.2% |
| 4 | .469 | .463 | 74.8% | .364 | 36.3% |
| 8 | .525 | .527 | 79.3% | .411 | 22.4% |

At four steps the 50% threshold is regret ≤0.31825. Disagreement grows while both choices deteriorate. A selector with additional actions, including PC-0, falls outside this bound. Reproduce from repository root with Python 3, standard library only.

```python
import json
from statistics import mean
with open("results/latent_prop/offline_medium.jsonl") as file:
    runs = [json.loads(line)["rows"] for line in file]
for k in "1248":
    per_instance = []
    for rows in runs:
        values = []
        for r in rows:
            if k not in r["k"] or "sb" not in r:
                continue
            sb = r["sb"]
            best = max(sb.values())
            if best <= 0:
                continue
            ids = [r["fresh"], r["pc0"]] + [r["k"][k][a]["ch"] for a in ("copy", "dyn")]
            f,p,c,d = [1-sb[str(j)]/best for j in ids]
            values.append((f,p,c,d,ids[2]!=ids[3],min(c,d)))
        per_instance.append(list(map(mean,zip(*values))))
    f,p,c,d,diff,o = map(mean,zip(*per_instance))
    print(k,c,d,diff,o,(p-o)/(p-f))
```

## 1. Decision-aware objectives

[Grimm et al., The Value Equivalence Principle, definition and §5](https://arxiv.org/pdf/2011.03506) require matching Bellman updates for selected policies and test functions. Their constrained-model experiments motivate allocating capacity to task-relevant predictions. Matching one classifier's logits is a narrower surrogate. It supplies no guarantee on tree cost or Bellman equivalence. [Voelcker et al., λ-models](https://arxiv.org/pdf/2306.17366) study latent decision-aware objectives and show how the choice of target and stochasticity can bias learning. Here use fixed recorded solver histories, without assuming a unique LP vertex for a set of bounds.

[Schrittwieser et al., MuZero, Methods](https://arxiv.org/pdf/1911.08265) train unrolled reward, policy and value predictions without reconstructing observations. [Rusu et al., Policy Distillation, §2 and loss comparison](https://arxiv.org/pdf/1511.06295) compare hard actions, regression and temperature-scaled KL in Atari. KL performed well there. Gupta's branching study below directly supports testing soft targets in MIP. None establishes a best temperature for this checkpoint. The paired CutWorld evidence above is the direct demonstration of reconstruction and decision metrics diverging.

**Concrete loss.** For each child, mask both teacher and student to the same true fractional set C. Let u and v denote fresh and corrected logits. Average each node equally. Start with T² KL(softmax(u/T) ‖ softmax(v/T)) plus a small mean squared error over corrected teacher rows, normalized per coordinate. Freeze encoder, transition and policy weights but backpropagate through the policy into the correction. Choose T and the auxiliary weight on training-instance validation, checking teacher entropy. Compare against reconstruction alone. If logits are nearly uniform, try mean squared error on node-centred logits as a replacement. Uniform offsets cannot alter the ranking. Avoid stacking all losses in the initial comparison.

The [actual head](../../bnb_wm/model/heads.py#L62) computes a scaled linear readout of Q(z) times tanh(K(h_i)+Z(z)). For fixed z the first-order sensitivity to a row perturbation is Kᵀ[(v_weights ⊙ Q(z) ⊙ (1−tanh²))/√H]. Reconstruction penalizes many directions with little readout effect. Conversely, score differences can flip under small perturbations. If the maximum absolute centred error is below half the teacher's top-two margin, the winner is preserved. Evaluate SB regret separately because imitation can preserve teacher mistakes. If actual training probes are available later, try pairwise logistic ranking weighted by normalized SB-score differences within a node, excluding ties and unresolved probes. Keep evaluation probes out of training.

## 2. Incremental graph inference

[InkStream](https://arxiv.org/pdf/2309.11071) maintains affected aggregations on a streaming graph with min/max restrictions. [Naman et al., RIPPLE++, §3.4.1](https://arxiv.org/pdf/2601.12347) handle feature changes and attention, including recomputation for affected aggregations. This is closer to the solver, but its GAT results do not price this GATv2 implementation. Both rely on limiting affected work. Tree siblings require independent cache versions.

[The solver](../../bnb_wm/solver/neural_bnb.py#L536) already caches static structure. A bound change can alter x, fractionality, basis flags, normalized reduced costs, tight-row counts and constraint duals. Max normalization alone can change distant features. [The encoder](../../bnb_wm/model/encoder.py#L238) updates both partitions from the same old tensor in each round, omits the final constraint update and pools variable rows globally. A changed attention target can alter every incoming weight. Cache reuse needs unchanged inputs and relevant neighborhoods, including destination features. For exact output, invalidate both changed rows and destinations receiving changed messages, one layer at a time. A fresh global pool still depends on all rows. Predicting z is an approximate shortcut.

For fixed widths, estimate variable message work by the fraction of directed incident edges touching invalidated destinations across layers, plus projections, pooling, cache and indexing. Expected best case is proportional to a small affected neighborhood. Worst case approaches a full pass plus overhead. At 500×1,000 and nominal density 0.05, an illustrative independent-edge calculation gives 1−(1−0.05²)^500 ≈ 71% probability that two columns share a row. This is a scale warning, not measured dirty coverage. Under a linear-cost approximation a 10 ms target against 200 ms allows roughly 5% of full cost. Measure coverage before building a cache. The practical alternative is a sparse summary of observed changes rather than exact network recomputation.

## 3. Observation-conditioned correction

[Becker et al., Recurrent Kalman Networks, prediction and update equations](https://arxiv.org/pdf/1905.07357) learn a latent observation and uncertainty, then combine a transition prior with a measurement using structured covariance. A small residual MLP borrows this separation. Its gates are not calibrated Kalman gains. The LP is already solved at the node, but preparing features, copying them and evaluating the network still cost time.

Start with prior b_i from either the copied state or the frozen transition. Predict h'_i = b_i + G(b_i, O'_i, ΔO_i), with the same small bottleneck MLP and zero-initialized output in each arm. Include the action ID indicator and direction equally. Use current and changed local features from the solver, with static objective coefficient. Save raw parent and child LP objectives separately. Column 15 is obj/(|obj|+1e−8), effectively constant for positive objectives. On fractional columns, bounds and reduced costs can be nearly uninformative. Check within-node variation. For a cheap graph extension use degree-normalized Aᵀ times changes in tightness and scaled duals. Existing column 16 already encodes tight-row counts. Compare against that baseline and preserve dual scales. A change in normalized duals need not indicate local structural change.

## 4. Multi-step supervision and data integrity

[Schwarzer et al., Self-Predictive Representations](https://arxiv.org/pdf/2007.05929) predict future latent targets using an action-conditioned rollout and a moving target encoder. MuZero directly supervises intermediate unrolled predictions. Here a fixed teacher suffices. First test one step, then unroll four with the same parameters and a loss at each visited child. Feed the **corrected** rows into the next step, including the row for the next recorded branch. Give both arms the same observed path, no future LP observations. This estimates tracking on teacher trajectories. Closed-loop quality still needs a solver run.

**Collection contract before any run.** Store instance hash, node and parent IDs, branch variable/direction, all local masks, static graph once, dynamic LP features and raw objective per node, teacher scores, teacher rows and anchor z/token history sufficient to reproduce [the actual chain](../../tools/latent_prop_offline.py#L76). Save complete paths or reconstruct them offline. No fresh intermediate row, token or global state may replace a predicted one in a multi-step evaluation. A row fractional at the end need not be fractional earlier. For replay, retain observations for all rows or the union of required rows along each path. A full 1,000×128 float32 state costs 512 kB per node, about 6.14 GB for 12,000 nodes before other fields. Store each node once, shard or subsample paths and check available space. With online lazy replay, charge for access to intermediate observations and sibling cache storage. Check equality to full-row correction on sampled paths.

The committed Phase A JSONL contains selected IDs, metrics and sampled SB maps. Fresh embeddings were in the solver's in-memory dictionary. Unless separately saved, evaluation needs deterministic replay or new cached traces. Match instance, path, fractional IDs, fresh winner and SB keys before reusing probes. Reuse 750051–750060 only as development data. Split 1300–1311 by instance for fitting and validation after hash checks. Keep 750061–750070 for the planned integrated comparison and 760000+ untouched. Reserve new disjoint confirmation instances before tuning.

## 5. Closest prior art and novelty limits

| Component | Closest verified primary evidence | Implication |
|---|---|---|
| Cheap branching using cached context | [Gupta et al., Hybrid Models for Learning to Branch, §§4–5](https://arxiv.org/pdf/2006.15212) combine root GNN information with current cheap node features via concatenation, modulation or generated weights, and test distillation. | Reusing embeddings, conditioning on LP features, and distilling a branching teacher are established. Include a small direct scorer on cached context and current observations. A depth-six anchor adapts their idea and is not an exact reproduction. |
| Parent-child supervision | [Gupta et al., Lookback for Learning to Branch](https://arxiv.org/pdf/2206.14987) exploit parent-child strong-branching relationships with parent-as-target regularization and smoothing. | Parent information and ranking continuity are established. The proposed filter predicts a new representation using realized child measurements. |
| Latent tree branching | [Strang et al., PlanB&B, model and tree-consistency loss](https://arxiv.org/pdf/2511.09219) learn sibling transitions, policy/value predictions and consistency for planning in B&B. | Latent B&B dynamics, sibling prediction, unrolled consistency and planning cannot be claimed as firsts. This proposal tracks an actually solved child to amortize inference. It does not simulate unavailable LP observations or establish planning. |
| Cached computation, filtering, decision targets | RIPPLE++, Recurrent Kalman Networks, SPR, MuZero and policy distillation above | These algorithmic components are precedented independently. |

The defensible research question is whether **repeated action-conditioned prediction followed by exact child LP observation correction** adds quality beyond equally informed cached and recurrent baselines at a deployable cost in best-bound B&B. This is a candidate combination, not a verified priority claim. I checked the linked primary PDFs and searched arXiv metadata on branching, embedding reuse, B&B world models, incremental GNNs and decision-aware losses. Coverage is not exhaustive. I did not verify an earlier equivalent end-to-end system or a theorem guaranteeing improvement. If the direct cached scorer wins, attribute the gain to context reuse. If only one-step tracking works, avoid claiming deep propagation.

## 6. Ranked CPU shortlist

These are proposed screens, separate from failed Phase A. No authorization to train is implied.

1. **Correct the variable rows at one step.** Cache a small split of full-policy paths. Freeze the existing networks. Compare copy + G and dynamics + G with identical observations, width, fitting budget, seeds, masks and global input. For clean isolation give both the same copied z, then check predicted z in both as a diagnostic. Include uncorrected copy and dynamics, an LP-only scorer and a parameter-matched cached-row + LP direct scorer. Compare reconstruction alone with reconstruction plus policy KL. Use instance-mean SB regret as primary and teacher agreement as secondary. Require ≥50% recovery and a paired gain against copy + G on ≥8/10 development instances before expanding. If the direct scorer matches it, there is no deployment case yet. Record effect sizes and instance intervals. Eight wins in ten is an engineering screen, not a two-sided 5% sign test.
2. **Test the missing graph signal if step 1 stalls.** On the same cached observations measure exact changed input rows and propagate dirty masks through the encoder schedule. Record incident edge fractions. Add the one-hop dual/tightness summary to both correction arms. Match dimensions with zeroed summaries and a within-instance shuffled-row negative control. Keep it only if it improves paired SB regret over local features and shuffled summaries, while fitting the total budget. If copy benefits equally, report graph information as the source. Defer exact incremental GAT if the affected work alone consumes the budget.
3. **Verify recurrence at affordable horizons if one step works.** Compare one-step-trained and four-step-unrolled correction with equal transition exposure. Run a matched recursive copy + G which carries its own corrected state, a fixed-anchor scorer and a compute-matched learned residual network without pretrained dynamics. Give every learned control the same branch information. Evaluate k=4 and k=8 plus depth-six anchoring to actual depths. Require ≥50% recovery at k=4 and at the intended operating horizon, ≥8/10 paired wins over recursive copy, and lower regret than the best cheap direct control. Require measured end-to-end incremental cost ≤10 ms/deep node for the proposed half-recovery screen, including feature preparation, cache access and amortized refresh under the same load. Only a later paired wall-time solver test against hybrid and the best control can establish speedup.

**Timing caution.** The original gate specifies single process. The reported 9.2 ms was under four-worker load. Remeasure both with identical thread settings. At that load refresh every four steps adds about 59 ms/node, every eight about 22, depth-six anchor about 9, and incremental full rows about 5 before correction. The estimated 21–24 ms allowance assumes full recovery. SB-regret recovery need not translate linearly to bound progress. A four-step offline win alone cannot justify refreshing every four levels.

## Open questions

- Does accurate tracking survive changes to the branching policy and therefore to LP histories? Do the residuals preserve strong choices where the teacher errs?
- Can action-specific information beat recursive observation-only updates once both get cheap row summaries? Check real rows with copied z before paying for a global transition.
- How much time and memory do cached observations, token updates and live sibling states consume? Would a faster encoder change the CPU trade-off? GPU performance remains unverified.
