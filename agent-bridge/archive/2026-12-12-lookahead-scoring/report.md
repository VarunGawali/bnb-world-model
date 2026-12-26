# Why accurate one-step dynamics can still choose a poor branch

12 December 2026 · CutWorld `8973e5f` · Joint v2, easy Set Cover · [Scoring variants](../../../results/real_child/easy_scoring_variants.md) · [Reanalysis](../../../results/lookahead_scoring/easy.json)

## Summary

- **Train a correction to the policy on all candidates of the same parent.** Start with normalized strong-branching (SB) product mass as the target and listwise cross-entropy on the final two-child score. When matched subtree labels are available, optimize disagreements by the work they cost.
- In the replay, only **3.40%** of the variance of clipped root-to-optimum child progress was within parents. This supports the scale hypothesis on these shortlists. The loss also sees a sampling mismatch. The trajectories follow chosen actions, while the ranker compares several counterfactual actions.
- True LP gains work with either product or sum (15.52 and 15.88 mean work regret). The imagined product gives 28.70. Changing the aggregation alone cannot recover the missing order.
- On 40 of 99 parents the gain floor makes every product equal. Policy tie-breaking recovers 5.76 regret units, leaving 22.94 against 19.94 for always taking the policy. The underlying signed gains still have little ranking signal.
- The policy remains the deployment reference. Results use one shortlist per sampled parent with a fixed optimum cutoff and most-fractional (MF) continuation. They establish neither a wall-time gain nor transfer to hard Set Cover.

## What the replay isolates

The [original check](../../../tools/real_child_check.py) samples from MF dives, shortlists by the **first** checkpoint's blend (phase 3 in the saved run), then evaluates each checkpoint's raw policy and lookahead on the same candidates. The SB reference maximizes the product of LP gains. The work reference minimizes the sum of child subtree counts below the known optimum. An SB pick can therefore have positive work regret. The study contains 20 instances, 99 parents, 495 candidate pairs and 990 child LPs, with no censored work records. Multiple parents share instances and may share dive prefixes.

| Joint-v2 score or LP reference | Mean within-parent Spearman vs true SB product | Parents with defined correlation | Mean work regret |
|---|---:|---:|---:|
| Policy | +0.521 | 99 | 19.94 |
| Original imagined reward + value − size | +0.101 | 99 | 26.52 |
| Original real-child score | +0.036 | 99 | 23.29 |
| Imagined bound product, floored | −0.027 | 59 | 28.70 |
| Imagined bound minimum, floored | +0.126 | 16 | 29.99 |
| Real-child value product, floored | +0.124 | 99 | 21.15 |
| Imagined signed bound sum, no floor | +0.114 | 99 | 28.35 |
| Imagined reward product, floored | +0.146 | 99 | 23.49 |
| Same dynamics bound head on real child encodings, product | +0.117 | 97 | 17.18 |
| Same dynamics bound head on real child encodings, signed minimum | +0.055 | 99 | 16.95 |
| Actual LP gain minimum | +0.757 | 99 | 20.59 |
| Actual LP gain sum | +0.908 | 99 | 15.88 |
| Actual LP gain product | 1 | 99 | 15.52 |

Spearman uses average ranks for ties and omits constant lists. Compare denominators before comparing correlations. Regret uses every parent and the original first-maximum convention. The first six rows use saved scores. Additional rows use replayed outputs. These are descriptive comparisons on the same data. The 4.42-unit average advantage of actual SB over policy is an opportunity estimate for imitation, with uncertain generalization. A perfect work choice has zero regret by definition.

**Two qualifications to the hypothesis.** First, the same dynamics bound head on *real* encodings produced lower sample mean regret than the policy despite weak overall SB correlation. This exploratory comparison uses extra LP solves and selects among several scores on the same small sample. It suggests that transition fidelity may matter too. It does not establish an improvement. Second, the raw directional signal is asymmetric. Against the corresponding true direction across all 99 lists, imagined bound differences have ρ = +0.196 down and +0.294 up, real-child value differences −0.020 and +0.296, and imagined rewards +0.239 and +0.463. The product needs both directions. Training should monitor directions separately and validate the final ranking. These correlations use true directional gains as reference, unlike the table.

**Variance decomposition.** For each parent p and its ten child outcomes y, compute meanₚ Var(y | p) / Var(y) using population variances. Raw child LP objective gives 0.49%. For y = clip((child LP − root LP)/(optimum − root LP), 0, 1), the ratio is 3.40%. A predictor given the exact per-parent mean could explain 96.60% of this normalized variance and tie every candidate. Holding direction fixed within parent reduces the remaining share to 2.77%. These are properties of the replayed targets under squared error. Actual training R² is unknown. The sampled easy shortlists differ from the easy/medium training paths. [Dataset normalization](../../../bnb_wm/data/datasets.py#L92) uses the anchored formula when possible and a legacy fallback otherwise. The mix of anchors in the lab data is unverified. The normalized target is a level, despite its relative units.

**Why the current targets can fail, in priority order**

1. **The loss compares the wrong examples.** The policy already receives hard CE and per-node standardized SB distillation when scores are present. In contrast, the [sequence loader](../../../bnb_wm/data/datasets.py#L779) supplies a path through a chosen variable. A child state from another candidate at that same parent is rarely a competing example in the same loss. Even the existing reward head targets a difference, yet its product underperforms the policy. Merely subtracting the parent after training cannot fix ordering by a sum since it subtracts the same constant twice. Phase 4 now includes dynamics supervision and selects the best checkpoint using policy validation accuracy. The old parent-value consistency defect was removed in v2. [Policy loss](../../../bnb_wm/training/losses.py#L43) · [Joint updates and selection](../../../bnb_wm/training/trainer.py#L791)
2. **The deployed score mixes objectives.** If reward equals change in progress and value equals current progress, summing r + γV over the two children equals (1+γ) times summed child progress minus twice parent progress. It double-counts the same outcome. V lacks a target for future work. The [size loss](../../../bnb_wm/training/losses.py#L159) supervises log(1+N). Adding two such predictions penalizes a product of shifted sizes. For example, (0,20) beats (6,6) under that penalty because 21 < 49, whereas summed work favors 12 over 20. Recorded subtree sizes also depend on continuation, incumbent and which nodes the collector records. The [earlier frozen phase-3 experiment](../../../results/child_outcomes/heads/summary.md) trained individual log-work regressors on 304 training parents. Its uncertainty leaves the joint-v2 paired-ranking question open.
3. **Gain flooring magnifies poor calibration.** Negative differences from separately predicted levels become 10⁻⁶. On the 40 all-nonpositive lists the product then chooses shortlist position zero, which inherits a different ranking. For the product, uniform random tie-breaking has expected regret 25.18 and policy tie-breaking 22.94. For the minimum, 83 lists are constant and policy tie-breaking yields 20.01. This mostly hands the decision back to the policy. Raw signed sums remain weak. A negative predicted gain can reflect model error even when the LP is perfectly monotone.
4. **Representation and evaluation details remain relevant.** The 0.64 copy-relative error and 0.003 bound Huber average over held-out paths. Latent spread falling from 0.10 to 0.065 could hide action-specific changes, but global contraction alone cannot explain poor real-child scores. Real and imagined comparisons also use different masks (actual fractionality versus inherited mask minus the fixing), and the product variants use different heads. A real-child reward score applies a head trained on predicted latents to encoded LP states. The depth-one check supplies no history. None of these comparisons isolates transition error by itself. [Study context](../../../docs/PROJECT_STATE.md#L155) · [Rollout](../../../bnb_wm/model/world_model.py#L304)
5. **Aggregation and the bonus are lower priorities here.** True gain sum nearly matches true product, while minimum trails both. Every child in this replay had an optimal LP, so the +10 bonus cannot explain this sample. In pure binary Set Cover, if a genuinely fractional column were the only free column in an uncovered row, its LP value would have to be one. Both fixings therefore admit integer completions by setting all remaining free columns to one. A feasible child may still meet the cutoff. The original harness gives the bonus to any unsuccessful LP status. Elsewhere, flag timeouts/errors as missing, and give certified closed subtrees zero remaining work under the chosen counting convention.

## What the primary sources establish

The links below point to inspected papers, author records and implementing teams' source files. Implementation evidence applies to the linked code. Full publisher texts for the older AAAI ranking paper and Nature MuZero article were inaccessible, so their numerical results and original hyperparameters are unverified here.

| Source | Finding relevant to this decision |
|---|---|
| [Farahmand, Barreto & Nikovski, AISTATS 2017, *Value-Aware Loss Function for Model-based Reinforcement Learning*](https://raw.githubusercontent.com/mlresearch/v54/gh-pages/farahmand17a/farahmand17a.pdf) | Compares transition kernels through discrepancies in expected successor values over a specified function class. This motivates preserving the quantities a decision reads. The proposed empirical ranking loss below is a narrower surrogate with no inherited MILP guarantee. |
| [DeepMind Mctx, backup](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py#L265-L278) and [Ye et al., EfficientZero, NeurIPS 2021, unrolled loss](https://github.com/YeWR/EfficientZero/blob/468bb0309f6d5a632a53da9c7d329f88fc9ebf8e/core/train.py#L131-L166) | MuZero-style search backs up reward plus discounted continuation. EfficientZero trains policy, value, value prefix and consistency along unrolls. A progress level substituted for remaining return has a different meaning. |
| [Lu, Ma & Tao, ICML 2026, Appendix A, Eqs. 8–10](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lu26v/lu26v.pdf) and [SCIP branch scoring](https://github.com/scipopt/scip/blob/65d4d997a6d8cb5a8a0013bb206a201582de8641/src/scip/branch.c#L2247-L2281) | Lu et al. describe the sum of child LP gains. SCIP implements product, weighted min/max and quotient scores with small-gain handling. Linear scoring (1−μ)min + μ max includes pure minimum at μ=0. The stored SB convention needs verification before treating scores as a particular product. |
| [Le Bodic & Nemhauser, Mathematical Programming 2017, SVB model documented by its coauthor in SCIP](https://github.com/scipopt/scip/blob/65d4d997a6d8cb5a8a0013bb206a201582de8641/src/scip/treemodel.c#L25-L59) | Repeating gains l,r until a gap G closes gives a tree-size proxy. Counting expanded internal nodes gives T(G)=0 for G≤0 and 1+T(G−l)+T(G−r) otherwise, for positive gains. Repeating fixed gains is a modeling assumption. |
| [Gasse et al., NeurIPS 2019, GCNN loss](https://github.com/ds4dm/learn2branch/blob/57e82603fba39c34ff81baf9bd0b5768f5a1a860/03_train_gcnn.py#L73-L86), [ranker training](https://github.com/ds4dm/learn2branch/blob/57e82603fba39c34ff81baf9bd0b5768f5a1a860/03_train_competitor.py#L187-L204), [rank labels](https://github.com/ds4dm/learn2branch/blob/57e82603fba39c34ff81baf9bd0b5768f5a1a860/utilities.py#L370-L383) | The GCNN uses candidate CE. Their SVMrank comparator groups examples by node and implements the Khalil-style bipartite ranking label at 80% of the best score. This is direct evidence for grouping competitors by parent. It does not choose an optimal loss for CutWorld. |
| [Scavuzzo et al., NeurIPS 2022, Tree MDP return](https://github.com/lascavana/rl2branch/blob/798b1f9402a621c8eff68277430928c5609ab755/agent.py#L215-L228) and [author abstract](https://github.com/lascavana/lascavana.github.io/blob/HEAD/_bibliography/papers.bib#L37-L44) | The tree implementation assigns the negative subtree count to the action. Shared live incumbents or cuts couple subtrees. The fixed cutoff and continuation used here make additive work a particularly clean local target. |
| [Strang et al., AAAI 2026, PlanB&B](https://github.com/abfariah/planbb/tree/198eebf302184748ec9f8d2d0a2f812d5c52ad2a), [node value and policy losses](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/core/train.py#L261-L293), [optional strong reward](https://github.com/abfariah/planbb/blob/198eebf302184748ec9f8d2d0a2f812d5c52ad2a/config/milp/reward.py) | Search improves policy targets, with learned subtree difficulty and distinct child supervision. The optional strong reward obtains normalized directional gains from solver probes. It is a separate design choice from latent reconstruction. |
| [DS4DM, B&B size prediction, sampler](https://github.com/ds4dm/bnb-size-prediction/blob/d88457da78065f32395b071e00bf0ca1bcb315af/sampler.py#L137-L161) and [regressor](https://github.com/ds4dm/bnb-size-prediction/blob/d88457da78065f32395b071e00bf0ca1bcb315af/train.py#L135-L147) | This research implementation regresses remaining node counts from sampled search prefixes. Forecasting the length of a run and choosing which of five alternate child pairs will require less work are distinct supervision problems. |

## Ranked changes by expected benefit per cost

These are proposed losses. The references motivate their ingredients. No paper establishes the best loss for this dataset. All checks below use CPU, a maximum of four threads, and a one-hour cap each. Cache the small frozen features once, group all candidates from each parent, and keep every parent of a given (tier, seed, instance) in the same split. Use the 20 instances for exploratory grouped folds only. Evaluate any chosen design on fresh instances. Score choices by mean excess work, report instance-clustered paired intervals, SB rank correlation with its denominator, and the fraction of policy choices changed. Report the cost of those changes separately for improvements and regressions.

### 1. Give the imagined child pair its own within-parent ranking loss

For candidate i, collect both direction-conditioned predictions. Form uᵢᵈ from the predicted change in global state, change in the selected variable embedding and predicted reward. Use a shared correction f on the symmetric pair [uᵢ⁻ + uᵢ⁺, |uᵢ⁻ − uᵢ⁺|]. Keep the policy logit ℓᵢ frozen in the first fit. Initialize the last layer of f at zero. The deployed score is

    sᵢ = stopgrad(ℓᵢ) + f(pairᵢ).
    Bᵢ = max(Δᵢ⁻, ε) max(Δᵢ⁺, ε),  Δᵢᵈ = LP(childᵢᵈ) − LP(parent).
    qᵢ = Bᵢ / Σⱼ Bⱼ,  Lₚ = −Σᵢ qᵢ log softmax(s)ᵢ.

Use ε = 10⁻⁶ for these LP units to match the oracle. Softmax of log B gives exactly q. It preserves product order and relative strength without exponentiating the raw product. The score gradient is softmax(s)ᵢ − qᵢ and sums to zero at each parent, so a parent-wide offset buys nothing. Relative label mass is insensitive to a common positive scale above the floor. Mask invalid candidates before normalization, skip singleton or effectively flat teacher lists, and average losses equally over eligible parents. Break final ties with the policy and use the policy when the correction is disabled. A fixed nonzero constant correction across the list leaves the policy ranking unchanged.

**Data.** The [transition dataset](../../../bnb_wm/data/datasets.py#L371) exposes candidate-aligned scores when present. Inspect the historical collector convention and flags for missing or invalid probes before treating these as B. If only score order is trustworthy, use midranks rᵢ increasing from worst to best and q = softmax(r/(k−1)) as a scale-free fallback for k>1, explicitly labeled imitation of that teacher. No directional labels are needed for this first objective. Match the actual top-five shortlist distribution. A single observed branch can supply a representation target for its own successor, never the unchosen successors.

**Cheap check.** Freeze joint v2, cache features for the 495 pairs and compare a L2-regularized linear correction with (a) the unchanged policy, (b) the same loss using only [z, hᵢ] and (c) the child features permuted among candidates of the same parent. Train on four instance folds and score the fifth, rotating all five. Use a fixed regularizer chosen before viewing outcomes. A gain reproduced by the parent-only model or by shuffled children weakens the case for paying for dynamics. Select checkpoints on held-out pair ranking and regret, since policy accuracy alone never evaluates f.

### 2. Replace the difference of absolute levels with a calibrated directional gain head

Use a shared, direction-conditioned head aᵢᵈ on [z, hᵢ, d, z′ᵢᵈ−z, h′ᵢᵈ−hᵢ]. Let cₚ = max(1, |LP(parent)|). Define

    tᵢᵈ = log(max(Δᵢᵈ, ε)/cₚ),   sᵢ = aᵢ⁻ + aᵢ⁺,
    Lₚ = CE(q, softmax(s)) + λ meanᵢ,ᵈ Huber(aᵢᵈ − tᵢᵈ).

The log-gain sum encodes a product. The common scale cancels in the ranking. Use λ=0.1 as a provisional starting point with Huber transition at one log unit. Keep the true zero floor in labels only. Exponentiation yields positive predictions, avoiding hard-clamped inference ties. Preserve direction labels even though the final aggregate is symmetric.

**Data and check.** A scalar SB product does not identify its two factors. Recover both actual LP gains with valid statuses from probes, or extend the replay to cache the two arrays already available as `out["gain"]`. Exclude errors, unresolved solves and censored measurements. Treat a certified closed branch explicitly under the scoring convention. Run the same small head with real successor features, imagined features and parent-only features in grouped folds. Compare directional rank accuracy, product ranking and regret. Strong real but weak imagined rankings would implicate the transition. Compare with the existing reward-head product to distinguish improved supervision from mere differencing.

### 3. Fine-tune on the cost of choosing the wrong pair when matched work labels exist

For the actual evaluation target define Wᵢ = Nᵢ⁻ + Nᵢ⁺ with the same MF continuation and cutoff. Use the first correction head, initialized from SB imitation, and give each strict comparison i,j with Wᵢ < Wⱼ a logistic loss

    Lₚ = Σᵢ,ⱼ (Wⱼ − Wᵢ) softplus(sⱼ − sᵢ) / Σᵢ,ⱼ (Wⱼ − Wᵢ).

Both sums use only those strict pairs. Omit all-tied parents. A one-node reversal matters less than losing hundreds of nodes at the same parent. Per-parent normalization limits outlier influence but also reduces the weight of expensive parents. Select by unnormalized held-out mean work regret. This is a ranking surrogate, with no guarantee of optimizing top-one regret.

**Data and check.** The saved JSON contains all five work totals. Ordinary trajectories provide subtree sizes only under their behavior policy, and generally cover one selected action. Use uncensored matched labels for this loss. For the first CPU comparison, fit just a linear correction on the logged policy, raw reward and score features with grouped folds. Compare SB-only, work-only and SB-initialized work training. Expect wide uncertainty with only 20 independent instances. Do not use the known optimum as an inference feature.

### 4. Retain policy priority when the child score cannot discriminate

Use argmax over the pair score with the largest policy logit among exact top ties. For a calibrated logit model a later selective rule can keep the policy choice unless the best pair score exceeds the policy choice's pair score by a validation-set margin δ. The δ=0 tie case is completely determined by the saved lists. This is a low-cost safeguard for comparing score variants. The measured product result of 22.94 still loses to policy. For this reason it ranks last as a route to a positive result.

## Open questions and reproducibility

The current evidence favors a target and training-distribution mismatch. A gain-aware model could still fail if its imagined states contain no incremental information beyond the parent policy. The held-out path loss does not resolve this. How often did the original lab trajectories store usable complete SB vectors? Did those scores use the same gain rule and LP iteration budget? Does the proposed correction retain its value when the cutoff, depth and incumbent change? Do distinct sampled parent records ever correspond to identical states? These remain open.

Run these commands from the repository root in the SCIP environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python tools/lookahead_scoring.py
PYTHONPATH=. python -m pytest -q tests
```

The [replay](../../../tools/lookahead_scoring.py) reads the saved scoring JSON and joint checkpoint and writes [easy.json](../../../results/lookahead_scoring/easy.json). It checks parent LP objectives, SB products, censoring and summed subtree counts against the original records. Intervening subtree solves matter when reproducing LP-dependent features. A shorter preliminary replay skipping them matched the SB products but reproduced only 273/495 real value products within the stated numerical tolerances. The final replay follows the original solve sequence and matches all 495 SB products, 495 imagined bound products and 495 real value products within tolerance. The LP sequence can affect basis-dependent features at the same objective. The precise feature responsible for the preliminary discrepancy remains unverified. The diagnostic tolerance on head products is relative 10⁻³ plus absolute 10⁻¹⁰.

**Verification.** The CPU replay completed successfully. All 16 external source links above returned HTTP 200 on 12 December 2026. The requested suite returned 490 passed and two previously documented failures in `tests/test_dataset.py`. Both `test_transition_dataset_item_shapes` and `test_pyg_collate_batch` reach the legacy subtree-size fallback with a fixture missing `depths` and raise `KeyError` at `bnb_wm/data/datasets.py:337`. The task's edit scope excludes those fixtures, the solver, training modules and bridge status file.
