# CutWorld and action-conditioned JEPA

30 December 2026 · Architecture review after Stage 2C

## Questions

1. Which JEPA model is the right comparison for a branching action?
2. What information can move between variables after an imagined intervention?
3. Does the predicted representation affect the solver's chosen action?
4. What experiment would distinguish a useful transition model from direct imitation?

## Summary

- The closest analogue is the **post-training stage of V-JEPA 2-AC**. Both can freeze a pretrained encoder and predict the next representation given actions. CutWorld learned its representation from supervised branching.
- CutWorld mixes variables in the encoder. Its transition mixes history globally and updates variable rows independently given the same global message. V-JEPA 2-AC also mixes spatial tokens inside its predictor.
- The strongest confirmed solver, A-3 with LP diving, branches using observed LP features and cached context. It supplies a strong baseline for testing whether imagined responses help.
- The first useful test is whether the predictor distinguishes sibling responses on variables other than the fixed one, before either child LP is solved.

## Papers and sources

| Primary source | Method and benchmarks | Comparison and result | Code |
|---|---|---|---|
| [Assran et al., I-JEPA, CVPR 2023](https://arxiv.org/pdf/2301.08243), §3 | Predict masked image blocks in feature space using positions and a moving-average target encoder. | ImageNet-1K linear evaluation against MAE and others. ViT-H/14 reached 79.3% top-1 in 300 pretraining epochs. | [I-JEPA](https://github.com/facebookresearch/ijepa) |
| [Bardes et al., V-JEPA, 2024](https://arxiv.org/abs/2404.08471) | Masked space-time feature prediction on video without action inputs. | Official Kinetics-400 attentive probes give 80.8% for ViT-L/16 and 82.0% for ViT-H/16 at 224. Figures from the authors' release. | [V-JEPA](https://github.com/facebookresearch/jepa) |
| [Assran et al., V-JEPA 2, 2025](https://arxiv.org/pdf/2506.09985), §3, Figs. 6–7, Eqs. 2–4 | Freeze the video encoder. Learn robot action-conditioned transitions from under 62 h of DROID with next-step and two-step feature losses. | Goal-image manipulation tests include Octo and Cosmos baselines. Demonstrates zero-shot grasp and pick-and-place with the planner on novel objects. | [V-JEPA 2](https://github.com/facebookresearch/vjepa2) |
| [Skenderi et al., Graph-JEPA, preprint revised 2025](https://arxiv.org/pdf/2309.16014) | Predict masked subgraph representations. Tests graph classification and regression. | On PROTEINS, mean accuracy 75.68% vs GraphCL 72.86%. This tests graph representations, with no branching intervention. | [Graph-JEPA](https://github.com/geriskenderi/graph-jepa) |

The V-JEPA 2024 comparison uses the official implementation and checkpoint table. I could not retrieve the original OpenReview PDF. The vision results establish what the architectures do. They supply no performance estimate for Set Cover.

## What corresponds to what?

| Component | V-JEPA 2-AC | CutWorld research model |
|---|---|---|
| State | Frozen per-frame spatial patch features, robot pose | [Bipartite graph encoder](../../bnb_wm/model/encoder.py) with variable rows H and pooled graph vector z |
| Action | End-effector change and gripper command | Branch variable j represented by its current embedding hⱼ and signed direction d |
| Transition | Block-causal attention across patches, pose and action at the current and earlier steps | [Temporal Transformer](../../bnb_wm/model/dynamics.py) over one token per step, then a shared residual MLP per variable |
| Target | Frozen next-frame patch grid, L1 loss, teacher forcing and autoregressive training | [Trainer](../../bnb_wm/training/trainer.py) supports global and variable MSE/cosine losses and optional bound and gain heads |
| Decision | Sample action sequences, minimise predicted feature distance to a known goal image, execute the first action | Branching creates **both** children. Proof requires accounting for both. The optimal solution and a goal embedding are unavailable. |

I-JEPA and V-JEPA learn representations through masking. Their exponential moving average target stabilises a changing encoder. V-JEPA 2-AC already has a frozen target representation. Adding another moving-average network to a frozen CutWorld encoder would leave identical initial weights unchanged.

### Where information can be lost

The [variable predictor](../../bnb_wm/model/dynamics.py#L112) implements the following update schematically.

```
token = concat(z, h[j], d)
z_next = normalise(z + temporal_update(history, token))
H_next[i] = LayerNorm(H[i] + MLP(H[i], z_next, h[j]))
```

The action embedding reaches every row. The direction reaches rows through z_next. The local update has no explicit selected-variable flag, new bound or constraint incidence. Two identical input rows must therefore produce identical outputs for a given action, even if one is fixed and the other remains free. In practice the old embeddings can encode structure and distinguish most rows. The equation shows a restriction, without establishing how often it matters.

A second difference concerns rollout training. The optional [global overshoot loss](../../bnb_wm/training/trainer.py#L367) rolls z forward with [recorded action embeddings](../../bnb_wm/data/datasets.py#L1057). Beyond step one, a chosen variable's embedding can contain information from the true intermediate LP. A fully imagined rollout given only future IDs and directions must obtain that embedding from its own predicted H. Compare these two protocols before claiming multi-step accuracy. This observation concerns the optional loss and is separate from Stage B's observation-corrected rollouts.

## What our experiments establish

- [Phase A and Stage B](../PROJECT_STATE.md) show why a similar embedding can still be a poor decision state. At four steps cosine was 0.989 for dynamics vs 0.984 for copying, yet top-choice agreement was 7.0% vs 8.3%. Real H with predicted z gave about 98% agreement. That isolates H as important to this policy and leaves open how much it uses z.
- With real LP observations after each action, eight-step regret recovery was 83% for pretrained dynamics, 82% for copy and 82% for random dynamics. [A-3](../../tools/latent_prop_solver.py) reuses depth-3 embeddings with current LP observations and needs no predicted successor to branch.
- [Stage 1](../../results/latent_corr/stage1_medium_analysis.txt) and [Stage 2C](../../results/latent_corr/stage2c_medium_analysis.txt) found that exact one-step product scoring of A-3's top three gained 0.73 and 0.68 percentage points of initial gap closure at 1,000 nodes respectively, each on four medium instances. The tested exact two-step planner lost 0.99 points to SB3 in Stage 2C. These results support a one-step target at matched nodes. Paying for six LP probes per node erased its practical appeal.

## Implications for the next experiment

1. **Test the existing model first.** On paired parent-basis probes, freeze the parent, branch variable and history. Predict both directions before observing either child. Compare each prediction with the correct and swapped child targets on a parent-defined set of non-fixed variables excluding j. Report the mean swapped loss minus correct loss, error against copying and performance when the action identity is shuffled. Aggregate by instance. A positive margin shows direction sensitivity. Swapping directions leaves the product unchanged, so product regret alone cannot test this.
2. **If local response is weak, try one sparse update.** Batch A-3's three variables × two directions. Provide d, an equality flag for i = j, the exact changed bound and a cheap aggregate over shared constraints. Predict the change in a small set of other variable representations with frozen real child encodings as training targets. Use directional LP gains as the main prediction task and test the incremental contribution of the latent loss. Keep child LP observations out of the inputs. Score the two predicted gains by the same product rule as SB3. Only the real solver can certify bounds or prune.
3. **Require attribution and solver benefit.** Match features, compute and training data against a direct product scorer, a direct two-gain regressor and the same transition without latent supervision. Query a held-out child property such as fractional-set turnover from the predicted state to test whether it carries reusable information. Compare fixed nodes, ordinary LP work and equal-time dual progress against A-3 with identical diving. Count feature extraction and all six predictions. The [budget](../PROJECT_STATE.md) is roughly 0.74 ms extra per node for a 0.25-point improvement, 1.4 ms for 0.5 points. Recheck with the actual solver.

If the direct two-gain baseline ties, the evidence supports fast strong-branching approximation. A stronger world-model claim requires evidence that predicting the successor representation improves decisions or enables useful additional queries. No training or solver run was performed for this review.
