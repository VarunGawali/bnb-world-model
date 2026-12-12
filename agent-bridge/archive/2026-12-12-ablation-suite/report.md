# CutWorld ablation suite and fresh strong-branching evaluation

13 December 2026 · Starting revision `50faa3b` · [Evaluator](../../../tools/sb_imitation_eval.py)

## Summary

- All three raw policies ranked full candidate sets worse than most-fractional branching (MF). Joint v2 selected the full strong-branching (SB) winner on 0/293 easy and 0/80 medium nodes. Audit the lab labels before using validation accuracy to predict solver behavior.
- **A narrow positive result replicated.** On 20 additional easy instances, joint v2 reranking MF’s top five reduced normalized SB loss from 0.698 to 0.477 (Holm p = 0.00012). The medium comparison missed the adjusted threshold. Neither tier established an advantage over choosing the highest-cost variable among those five.
- Check shortlist coverage before interpreting job 009. The earlier work-regret study used a fractionality blend. Job 009 takes its five candidates from the raw policy.
- Joint predicts held-out easy/medium transitions better than copying. Its downstream benefit from the dynamics loss remains unverified pending job 010. Compare equally trained policies with rollout disabled.
- Root zero-half cuts reduced easy tree size by 31% in the prior solver study. Evidence for a speedup or a learned cut-frequency benefit remains insufficient.

## Full strong-branching evaluation

The primary sample has **379 nodes from 73 instances**, 35,737 candidate variables and 71,474 child LP probes. All directions were feasible. The two main tiers have 150 and 40 prefix nodes plus 143 and 40 dive nodes respectively. Depths span 0–12 and 0–8. Entries are instance means [95% cluster bootstrap interval]. Larger accuracy and Spearman are better. Smaller normalized loss is better. All-zero bootstrap intervals mean no observed successes, with no guarantee of zero population accuracy.

### Easy (50 instances, 293 nodes)

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.014 [0.013, 0.014] | 0.068 [0.066, 0.070] | 0.000 [0.000, 0.000] | 0.809 [0.802, 0.817] |
| MF | 0.050 [0.027, 0.077] | 0.219 [0.162, 0.280] | 0.735 [0.724, 0.746] | 0.661 [0.629, 0.690] |
| highs_retrain/phase4_final | 0.003 [0.000, 0.010] | 0.010 [0.000, 0.023] | -0.192 [-0.210, -0.173] | 0.959 [0.950, 0.968] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.007 [0.000, 0.017] | -0.147 [-0.168, -0.125] | 0.983 [0.978, 0.988] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.003 [0.000, 0.010] | -0.175 [-0.192, -0.158] | 0.952 [0.939, 0.963] |

[All paired tests](../../../results/sb_eval/easy.md) · [Per-node results](../../../results/sb_eval/easy.json)

### Medium (20 instances, 80 nodes)

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.007 [0.007, 0.007] | 0.033 [0.033, 0.034] | 0.000 [0.000, 0.000] | 0.825 [0.812, 0.839] |
| MF | 0.050 [0.013, 0.100] | 0.237 [0.138, 0.350] | 0.869 [0.861, 0.877] | 0.576 [0.526, 0.629] |
| highs_retrain/phase4_final | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.365 [-0.389, -0.342] | 0.969 [0.955, 0.981] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.286 [-0.310, -0.263] | 0.993 [0.989, 0.996] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.395 [-0.418, -0.375] | 0.971 [0.960, 0.981] |

[All paired tests](../../../results/sb_eval/medium.md) · [Per-node results](../../../results/sb_eval/medium.json)

### Hard (3 instances, 6 nodes) · pilot only

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.004 [0.004, 0.004] | 0.020 [0.019, 0.021] | 0.000 [0.000, 0.000] | 0.830 [0.815, 0.844] |
| MF | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.927 [0.922, 0.930] | 0.507 [0.386, 0.684] |
| highs_retrain/phase4_final | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.465 [-0.467, -0.463] | 0.994 [0.991, 0.999] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.362 [-0.369, -0.358] | 0.993 [0.989, 0.997] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.466 [-0.471, -0.458] | 0.966 [0.914, 0.997] |

[All paired tests](../../../results/sb_eval/hard.md) · [Per-node results](../../../results/sb_eval/hard.json)

### What the full list changes

Joint v2 lost to MF by **+0.291** [0.259, 0.325] normalized SB loss on easy and **+0.395** [0.341, 0.447] on medium (both Holm p = 0.00048). Relative to heads-only, joint reduced loss by 0.032 [0.020, 0.045] and 0.022 [0.012, 0.033] (both Holm p = 0.00048), while its rank correlations were worse. Relative to old phase 4 the loss differences were −0.008 [−0.019, 0.003] and +0.002 [−0.011, 0.015]. [Heads](../../../results/jobs/006-retrain-heads/summary.txt) and [joint](../../../results/jobs/007-retrain-joint/summary.txt) differ in encoder updates, training set (3,251 vs 2,451 files), schedule and dynamics loss. The contrast cannot isolate the dynamics contribution.

The average distance to an integer of joint's first choice was **0.042 vs the SB winner's 0.393** on easy and **0.023 vs 0.366** on medium. In the [earlier study](../../../tools/real_child_check.py#L160-L165), every method ranked the same five candidates selected by an 80% fractionality blend. Its [19.9 vs 28.0](../../../results/real_child/easy_scoring_variants.md) measures excess downstream MF subtree work within that list. Its [+0.521 correlation](../../../results/lookahead_scoring/pair_correction.md) also conditions on the list. Neither statistic measures retrieval across the 21–98 easy or 127–172 medium candidates here.

**Follow-up suggested by this discrepancy.** After seeing the main results, I restricted the policy to the five most fractional candidates, with no policy contribution to their selection. Joint's within-five Spearman rose to +0.652 easy and +0.698 medium. Its loss measured against the *full* SB optimum fell to 0.418 and 0.321 respectively, beating MF by 0.243 [0.210, 0.276] and 0.255 [0.177, 0.334]. These exploratory estimates appear under `exploratory` in the per-tier JSON.

**Implication for [job 009](../../../jobs/queue/009-pair-correction.sh).** A reranker restricted to the [raw policy's top five](../../../tools/pair_correction_train.py#L127) can retrieve a full SB winner on at most 0.3% of easy and 0% of medium by instance weight on this sample. This ceiling applies to exact SB hits, not to work savings or to the unobserved lab data. Log coverage and best achievable loss *before* fitting the correction. Compare policy-only, MF-only and a fixed-size union with identical downstream rerankers.

### Independent follow-up

I fixed the joint v2 checkpoint, MF top five, comparison rules, sample sizes and loss before generating another 20 easy instances (seeds 200–201, 115 nodes) and 10 medium (seed 200, 40 nodes). These use the same sampling protocol and different generator draws from the primary sample. All controls choose from those same five. MF takes the most fractional, uniform averages over the five choices, and cost maximizes the original objective coefficient, breaking ties by MF order. The denominator is still the best SB product over **all** candidates. The six two-sided paired tests form one Holm family, separate from the main tables.

| Tier | Control | Joint loss | Control loss | Joint − control [95% CI] | p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| easy | MF | 0.477 | 0.698 | -0.2210 [-0.2701, -0.1742] | 2e-05 | 0.00012 |
| easy | Uniform | 0.477 | 0.677 | -0.1999 [-0.2290, -0.1720] | 2e-05 | 0.00012 |
| easy | Highest cost | 0.477 | 0.517 | -0.0398 [-0.0814, 0.0001] | 0.0806 | 0.1612 |
| medium | MF | 0.379 | 0.543 | -0.1637 [-0.2636, -0.0573] | 0.01953 | 0.05859 |
| medium | Uniform | 0.379 | 0.532 | -0.1533 [-0.2199, -0.0782] | 0.007812 | 0.03125 |
| medium | Highest cost | 0.379 | 0.407 | -0.0284 [-0.0918, 0.0408] | 0.4453 | 0.4453 |

[Paired estimates](../../../results/sb_eval/replication/reranking.json) · [Easy records](../../../results/sb_eval/replication/easy.json) · [Medium records](../../../results/sb_eval/replication/medium.json)

A useful restricted ranking signal survives on fresh instances. Medium vs MF has a marginal bootstrap interval below zero but Holm p = 0.0586. At the 5% family threshold only easy vs MF and both uniform contrasts pass. Keep the inexpensive cost control in every solver test. These data establish neither a unique benefit of neural features nor lower solve time.

### Protocol

The sampling policy is independent of the three checkpoints. Each instance uses fresh generator draws from [the benchmark harness](../../../tools/run_benchmark.py#L68), with uniform costs in [1,10] and density 0.05. Seeds 100–104 each supply ten easy instances (200×400). Seeds 100–101 each supply ten medium instances (500×1000). The hard pilot uses three instances from seed 100 (1000×2000). These seeds are separate from the recorded benchmark and cut-policy splits. The original lab training corpus lacks a locally available hash manifest, so training-set disjointness cannot be independently certified.

- **Search prefixes.** Branch on the most fractional variable (MF), solve both children and select the smallest open LP bound, breaking ties by insertion order. Start with a feasible root rounding-and-repair incumbent and update it on integral search children. Sample zero-based best-bound visits 0, 4 and 12 on easy, 0 and 4 on medium, and the root on hard.
- **Dives.** From the root, fix the MF variable in a seeded random direction. Sample depths 4, 8 and 12 on easy, 4 and 8 on medium, and 4 on hard. Skip repeated bound vectors, pruned nodes and lists with fewer than two candidates. Sampling stops on an integral, infeasible or cutoff node. The hard pilot has insufficient independent instances for a generalization claim.
- **Oracle.** Evaluate every candidate with 10⁻⁴ < xⱼ < 1−10⁻⁴, matching the [solver tolerance](../../../bnb_wm/solver/classical_bnb.py#L330). Probe both directions in a separate HiGHS LP backend so labeling cannot affect the search. Use Bⱼ = max(10⁻⁶, zⱼ⁻−z) max(10⁻⁶, zⱼ⁺−z). A certified infeasible direction receives the current full incumbent gap. Any unresolved LP stops collection. Feasible gains use the reoptimized objective even if above the incumbent. This follows the bridge definition of full SB, distinct from the cost-based infeasibility fallback in [the classical solver](../../../bnb_wm/solver/classical_bnb.py#L438).
- **Policies.** The old final, frozen-encoder heads-best and joint-best checkpoints use the same [encoder features](../../../bnb_wm/solver/neural_bnb.py#L502) and unblended policy logits. No cuts or rollout enter the test. Each compressed cache contains variable bounds, LP objective, primal and dual features, basis codes, cutoff, depth, source, directional gains, infeasibility flags and the complete candidate SB vector (NaN outside the candidate set). JSON records include checkpoint SHA-256, instance hashes, candidate counts and per-node metrics.
- **Metrics.** Accuracy at k credits any oracle maximizer among the first min(k, candidate count) predictions. Exact predicted ties use ascending variable index. Spearman uses average ranks and excludes undefined constant lists. SB loss is 1−B(pick)/max B. Random is the exact uniform-permutation expectation for each node, including ties, so it introduces no Monte Carlo noise.
- **Statistics.** Average nodes within each instance, then instances equally within tier. Use 10,000 instance bootstrap draws (seed 20261212) and percentile intervals. Paired differences use the same eligible nodes for each pair. Test the mean paired difference by two-sided sign flips at the instance level, assuming exchangeability under the null. Enumerate up to 16 nonzero differences, otherwise draw 50,000 flips (seed 20261213) with plus-one correction. Holm adjustment covers all 24 checkpoint-versus-checkpoint and checkpoint-versus-MF tests per tier. Intervals are marginal. These comparisons condition on the trained weights and do not quantify training-seed uncertainty.

## Research findings

**Branching evaluation.** Gasse et al., *Exact Combinatorial Optimization with Graph Convolutional Neural Networks* (NeurIPS 2019), test acc@1/3/5/10 with full credit for any highest-scoring candidate. They separately evaluate transfer on increasingly large instances, recording solver status, wall and solver time, nodes, LPs and gap. Their Set Cover transfer suite scales rows with 1,000 columns, whereas CutWorld grows both dimensions. Their mean-convolution and no-prenorm variants motivate matched architectural ablations. Compare absolute scores within this harness. A solver comparison also needs matched features or an explicit account of their differences, identical seeds, stopping rules, solver settings and inference cost. [Authors’ accuracy code](https://github.com/ds4dm/learn2branch/blob/57e82603fba39c34ff81baf9bd0b5768f5a1a860/04_test.py#L95-L105) · [Transfer and metrics](https://github.com/ds4dm/learn2branch/blob/57e82603fba39c34ff81baf9bd0b5768f5a1a860/05_evaluate.py#L150-L155) · [Repeated training and ablations](https://github.com/ds4dm/learn2branch/blob/57e82603fba39c34ff81baf9bd0b5768f5a1a860/README.md)

**Where dynamics could matter without rollout.** Gelada et al., *DeepMDP* (ICML 2019, §7 and Figs. 2–3), share the encoder between C51 and auxiliary reward/latent-transition objectives. They report gains across the Atari suite and compare with observation reconstruction, next-observation and next-logits targets. Schwarzer et al., *Data-Efficient Reinforcement Learning with Self-Predictive Representations*, explicitly weight current and future representation losses separately in their implementation. Tang et al. (ICML 2023, §6 and Appendix I) find BYOL-RL improves over its baseline on most games in their multi-task setting, while bidirectional prediction has comparable aggregate performance to BYOL-RL and mixed game-level effects. These are precedents in RL. The CutWorld claim needs an intervention on the shared encoder with the identical policy-only inference path. [DeepMDP paper](https://raw.githubusercontent.com/mlresearch/v97/gh-pages/gelada19a/gelada19a.pdf) · [SPR implementation](https://github.com/mila-iqia/spr/blob/0b9dd4e7b9bbdfaecdf9a3713bf5931fb54ab0ca/src/algos.py#L128-L137) · [Understanding Self-Predictive Learning for Reinforcement Learning](https://raw.githubusercontent.com/mlresearch/v202/gh-pages/tang23d/tang23d.pdf)

**Cut timing.** Li et al., *Learning to Configure Separators in Branch-and-Cut* (NeurIPS 2023), restrict separator configurations and use NeuralUCB with relative solving-time reward at selected rounds, holding the configuration between updates. This supports a contextual decision at a specified point in the solve. Paulus et al., *Learning to Cut by Looking Ahead* (ICML 2022, Table 3), combine learned ranking with a hand-set stalling rule in their root application. Their downstream timing excludes root cost. CutWorld should charge feature extraction, separation, reoptimization and the extra cost of larger LPs. A cheap next comparison is to defer a globally valid zero-half round until a fixed number of nodes have been processed. At that checkpoint, compare skip, one round and a fixed cap, using the same pre-decision search state. Features can include elapsed time, current gap and recent LP throughput. Conditioning on eventual no-cut solve time would leak the outcome. [Li et al., authors’ method and results](https://github.com/mit-wu-lab/learning-to-configure-separators/blob/f7ec0a9f8d3d64cc6de6c3c99b681fc371a7d162/index.html#L87-L94) · [Paulus et al., paper](https://raw.githubusercontent.com/mlresearch/v162/gh-pages/paulus22a/paulus22a.pdf)


## Ablation design

Use one decision at a time. Keep candidate lists, incumbents, LP tolerances, cuts, tie rules and budgets fixed unless they are the intervention. Record action changes and inference time. The proposed test in each row operates on paired instance summaries, averaging repeated nodes and solver seeds within instance first. Use two-sided sign flips and a paired bootstrap CI, Holm-adjusted across planned contrasts for each question. For solved counts use exact McNemar on discordant paired outcomes at a fixed seed. Repeat training with matched seeds and show each seed's effect separately before generalizing across training runs. “Ready” means evidence is already available. “Week” means plausible by next week with the listed dependency. “Later” requires new training or broader validation.

| Component and claim under test | Decision and control | Primary metric and paired test | Current evidence | Missing work and timing |
|---|---|---|---|---|
| Graph encoder improves representation | Rank the same candidates with variable MLP, Gasse-style bipartite GCNN and GATv2, holding readout and policy fixed | Full SB loss, sign flips for each encoder contrast | [Existing comparisons](../../../results/sb_eval/easy.md) all share the architecture | **Later, GPU** retrain from common data with matched tuning budgets, CPU rescore |
| Cross-attention adds global information | Replace attention readout with mean pooling and then remove global input | SB loss, sign flips vs attention | [Policy path](../../../bnb_wm/training/trainer.py#L86-L115) has no isolated readout comparison | **Later, GPU** retrain each variant, CPU evaluate and time |
| Policy can retrieve strong branches | Raw policy over all fractionals vs MF and uniform expectation | acc@1, acc@5, rank and loss, sign flips vs MF | [Easy](../../../results/sb_eval/easy.md) and [medium](../../../results/sb_eval/medium.md) negative for all three | **Ready** for these weights. **Week, lab CPU** audit stored labels |
| Policy can rerank a cheap shortlist | Joint applied to MF top five vs MF, random-five and cost rule | Full SB loss, six sign-flip contrasts | [Separate-seed follow-up](../../../results/sb_eval/replication/reranking.json) | **Ready** offline. **Week, CPU** time the same rule inside B&B |
| Unfreezing the encoder helps | Compare frozen vs trainable encoder without dynamics loss, identical data and schedule | Policy-only SB loss, sign flips | [006](../../../results/jobs/006-retrain-heads/summary.txt) vs [007](../../../results/jobs/007-retrain-joint/summary.txt) confounded | **Later, GPU** matched frozen run against 010 |
| Latent dynamics predicts transitions | Predict actual recorded actions vs copy and shuffled directions, report horizons 1/3/5/10 separately | Paired latent and per-variable MSE differences vs copy, sign flips by file | [Joint easy + medium](../../../results/jobs/008-alignment-breakdown/easy_medium.json) mean latent error ratio 0.64, per-variable MSE 0.026 vs 0.032. [Hard](../../../results/jobs/008-alignment-breakdown/hard.json) latent ratio 11.02 | **Ready** descriptive. **Week, lab** export file-level errors, spread and horizon curves |
| Phase 4 auxiliary dynamics improves policy | 007 vs [010](../../../jobs/queue/010-retrain-nodyn-ablation.sh), identical policy-only inference | Preselect full SB loss on easy and medium, sign flips with Holm across tiers. Show shortlist loss separately | [007](../../../results/jobs/007-retrain-joint/summary.txt) available. No 010 weights at starting revision | **Week, GPU** 010 then CPU cache replay. **Later** repeat paired training seeds |
| Imagined transitions improve branching | Fixed candidates and policy vs residual using parent only, shuffled or correct child pairs | Excess subtree work under common cutoff, paired sign flips | [99 parents](../../../results/lookahead_scoring/pair_correction.md) pair −1.12 [−4.12, +1.33] vs policy. [Imagined score](../../../results/real_child/easy_scoring_variants.md) 26.5 vs policy 19.9 | **Week, lab** 009 plus coverage check. **CPU** evaluate frozen corrections on fresh work labels |
| Value head improves child ranking | Remove value term alone on identical real and imagined children | Work regret, sign flips. Track ties and rank | [Real-child value product](../../../results/real_child/easy_scoring_variants.md) 21.2 vs policy 19.9 | **Week, CPU** drop term. **Later, GPU** drop training loss to test representation |
| Size head reduces search work | Hold other terms fixed and set size weight to zero, test node ordering separately | Work regret and solved-tree log nodes, sign flips | [Combined score](../../../tools/real_child_check.py#L89-L94) does not isolate size | **Week, CPU** score removal. **Later, GPU** retrain without size supervision |
| Reward and bound prediction resolve differences | Turn reward off in the composite score, compare bound products with policy and true gains | Within-node rank and work regret, sign flips | [Imagined bound product](../../../results/real_child/easy_scoring_variants.md) 28.7 vs SB 15.5 | **Week, CPU** remove reward alone. **Later, GPU** fit directional gains and compare to direct parent prediction |
| Leaf gate saves computation | Enable vs disable [lookahead skip](../../../bnb_wm/solver/neural_bnb.py#L998) with cuts fixed | Log wall time, sign flips. Report skips and gap | Code path only | **Week, CPU** gate toggle if rollout retained |
| Cost-to-go improves node selection | [Learned priority](../../../bnb_wm/solver/neural_bnb.py#L1132) vs best bound at fixed branching | Gap at timeout, sign flips | No isolated outcome established | **Week, CPU** pilot if trained weights verified. **Later, GPU** larger benchmark |
| Zero-half separation shrinks easy trees | Root-only vs no cuts, same solver | Log shifted nodes to proof and time, sign flips | [30 easy](../../../results/zerohalf_e2e_fast/easy.md) shifted geometric mean nodes 1,455 → 1,002 (−31%, reported p = 0.000209). Time 6.3 → 5.9 s (p = 0.152). [15 medium](../../../results/zerohalf_e2e_fast/medium.md) gap 16.72% → 16.74% | **Ready** easy node result. **Week, CPU** replicate under chosen branch rule |
| Cut selection improves a fixed pool | Same valid pool and budget, random vs efficacy vs trained scorer | Root gap closed after re-solve, sign flips | [Gomory headroom](../../../results/cut_opportunity/medium.md) small. [Phase 5 head](../../../docs/PROJECT_STATE.md#L60-L65) unused in reported solver | **Week, CPU** verify activation and oracle headroom. **Later, GPU** train only if headroom exists |
| Cut timing saves wall time | Skip vs fixed rounds vs adaptive stopping at same decision points | Log shifted time including features, sign flips vs best fixed selected on train | [130 held-out easy](../../../results/cut_policy/easy.md) ridge time ratio 1.033 [0.994, 1.075] vs none | **Week, CPU** fixed delayed-round pilot. **Later** train and validate gate on separate seeds |
| Integrated solver improves practical outcomes | Factor branch rule × root cuts, with MF, SB-budget variants, old blend and SCIP reference | Easy solved/time, McNemar and sign flips. Medium fixed-time proven gap, sign flips | [Prior budget results](../../../docs/PROJECT_STATE.md#L18-L43) concern older weights | **Week, CPU** easy with joint, old and MF. **GPU lab** medium. **Later** matched GCNN and second problem class |

For solver comparisons, count nodes to proof on fully solved panels only. Under timeouts, report solved fraction, paired gaps, primal and dual trajectories and nodes per second. Fewer processed nodes can mean slower inference. Record feasibility checks and LP termination statuses, disable learned pruning and preserve certified fathoming. An isolated gain in imitation, transition fidelity or tree size does not establish a speedup.

### How to interpret job 010

Verify the same phase-3 initialization hash, trajectory split, order, optimizer steps, batch sizes, skipped batches and selection rule in [the no-dynamics run](../../../scripts/retrain_phase4_nodyn.sh) and 007. Check the actual nonzero loss terms and gradients. Compare best checkpoints under the same validation criterion and show matched final epochs as a sensitivity check. If alignment improves alone, claim better transition prediction. If policy-only loss improves across matched runs, the evidence supports an auxiliary training effect. Demonstrating use of imagined children still requires beating the parent-only and shuffled controls. Both runs start from phase 3, so this contrast isolates continued dynamics supervision during phase 4 only.

## Open questions and priority checks

1. **What target did the 39.6% validation score measure?** [Job 007](../../../results/jobs/007-retrain-joint/summary.txt) uses [stored candidate sets and local labels](../../../bnb_wm/training/trainer.py#L86-L115). The [soft loss](../../../bnb_wm/training/losses.py) already standardizes SB scores within node, while its accuracy uses the hard label. On untouched lab files, first check that `action_set[local_label] == branching_var` and that the corresponding stored score is maximal. Report the fraction of discrepancies, ties, clipped or sentinel scores and candidate coverage against the LP fractionality mask. Replay a small matched sample through both labelers, comparing directional gains, sign, index order, raw features and logits. This audit needs the original data. A label error remains a hypothesis.
2. **How much is distribution shift?** The [sampled easy training file](../../../results/jobs/002-data-inventory/log.txt#L252-L261) has 100 rows and 200 columns, half each current easy dimension. The [sampled medium file](../../../results/jobs/002-data-inventory/log.txt#L85-L94) matches current medium dimensions. Stratify by graph size, depth, number of candidates and source policy. Measure separately on trained-policy trajectories and on MF trajectories. The present cache describes relatively shallow MF search.
3. **Does reranking pay for the encoder?** Compare MF, highest cost among MF’s five, joint among the same five and the existing blend at equal time on unseen instances. Log throughput and work to proof. Before any broader claim, repeat with other cost distributions and a second problem family.

## Reproduction and checks

Run from the repository root with the project CPU environment. The coordinator uses at most three LP workers, joins them, then scores models on CPU. HiGHS 1.16.1 produced these labels. Existing caches are reused and the requested tier tables are rewritten. Use a separate output directory for a fresh LP collection. To add a checkpoint while retaining the original tables, copy the primary NPZ files into the new directory and pass it via `--out`.

```bash
PYTHONPATH=. python tools/sb_imitation_eval.py --tiers easy medium hard
PYTHONPATH=. python tools/sb_imitation_eval.py --replication
# Once job 010 is available
mkdir -p results/sb_eval/job010
cp results/sb_eval/nodes_*.npz results/sb_eval/job010/
PYTHONPATH=. python tools/sb_imitation_eval.py --out results/sb_eval/job010 --checkpoints \
  checkpoints/retrain_v2/joint/phase4_best.pt \
  checkpoints/retrain_v2/joint_nodyn/phase4_best.pt
```

- Across both panels, all 103 instance hashes were unique. Checked LP feasibility, bounds, objective, candidate masks, gain products and highest-cost control against the caches. Replayed the primary tables from cache.
- On the first root of each tier, direct forward passes using the training graph builder matched the solver's raw policy logits exactly for all three checkpoints. On the first easy and medium roots, the largest absolute SB difference from the classical solver was below 8 × 10⁻¹⁰. No primary infeasible direction exercised the full-gap rule. The [checkpoint loader](../../../bnb_wm/training/checkpoint.py#L94) warns about dropping a nonzero legacy `dynamics.h_cons_proj`. Policy evaluation never calls dynamics. Comparisons involving old imagined states carry that compatibility caveat.
- `PYTHONPATH=. python -m pytest -q tests` gave **491 passed, 2 failed**. Both `tests/test_dataset.py::test_transition_dataset_item_shapes` and `tests/test_dataset.py::test_pyg_collate_batch` hit `KeyError: 'depths'` in the [existing subtree fallback](../../../bnb_wm/data/datasets.py#L337). The evaluator does not use that dataset loader. The task's file restrictions exclude dataset and fixture changes as well as edits to the bridge inbox and project state.
