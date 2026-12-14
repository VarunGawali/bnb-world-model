# Product strong-branching collector

13 December 2026 · Base revision `dfc5046` · [Collector](../../../tools/collect_sb_product.py) · [Tests](../../../tests/test_collect_sb_product.py) · [Draft job 011](../../../jobs/drafts/011-collect-sb-product.sh)

## Summary

- Collected **370 complete branching decisions** across 20 easy and five medium Set Cover instances. Every stored local label and global branch variable matched the product-SB winner.
- Mean winner fractionality was **0.375 easy and 0.333 medium**. No winner had fractionality below 0.1. This gives the intended training signal. The original collector's formula remains unverified.
- Saved graphs reproduced live solver logits exactly on 75 sampled nodes with a fixed initialized model and six replayed nodes with the trained joint v2 checkpoint.
- The lab draft targets up to **132,000 decisions from 920 instances**. Estimated runtime is 9.3 hours on four workers at pilot rates. The draft has not been queued or run on the lab PC.

## Pilot

[Label audit](../../../results/sb_collect/label_audit.json) · [Easy timings](../../../results/sb_collect/easy.jsonl) · [Medium timings](../../../results/sb_collect/medium.jsonl) · [Easy trajectories](../../../results/sb_collect/easy/) · [Medium trajectories](../../../results/sb_collect/medium/)

| Statistic | Easy 200 × 400 | Medium 500 × 1000 |
|---|---:|---:|
| Seed and instance indices | 1000, 0–19 | 1100, 0–4 |
| Recorded nodes per instance | 16 | 10 |
| Nodes and maximum depth | 320, 9 | 50, 5 |
| Directional SB probes | 48,920 | 14,942 |
| Mean candidate fractionality | 0.237 | 0.173 |
| Mean / median winner fractionality | 0.375 / 0.391 | 0.333 / 0.341 |
| Mean within-node Spearman, SB vs fractionality | +0.704 | +0.859 |
| Winner is most fractional | 17/320 (5.31%) | 1/50 (2.00%) |
| Winner fractionality below 0.1 | 0/320 | 0/50 |
| Recorded label equals SB argmax | 320/320 | 50/50 |

The [audit](../../../tools/label_audit.py) averages over nodes, using variable feature 14 for distance to the nearest integer. A most-fractional hit includes tied maxima within 10⁻⁹. These are descriptive results on shallow expert-search prefixes. High rank correlation coexists with different first choices. Even when both directions have room to move, their objective gains depend on the LP.

All 25 searches reached the node cap. None claimed a proof. The 25 compressed files total 3,572,957 bytes. Use fresh output paths to regenerate, or repeat the same commands to check resumability. Both repeats skipped every completed file.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/collect_sb_product.py --tier easy --seeds 1000 --instances 20 \
  --workers 4 --max_nodes 16 --check 3 --out results/sb_collect
python tools/collect_sb_product.py --tier medium --seeds 1100 --instances 5 \
  --workers 4 --max_nodes 10 --check 3 --out results/sb_collect
python tools/label_audit.py --data_dir results/sb_collect/easy results/sb_collect/medium \
  --per_file 300 --out results/sb_collect/label_audit.json
```

## Search and schema

[Benchmark instances](../../../tools/run_benchmark.py#L68) use training seeds ≥ 1000, separate from evaluation including the 200–201 follow-up. The collector starts with a checked feasible rounding-and-repair cover. It solves both children of the chosen variable and orders open nodes by child LP objective, breaking ties by creation order. The search uses no cuts, learned pruning or policy shortlist. A second LP backend handles [full SB probes](../../../tools/sb_imitation_eval.py#L103-L118) so exploratory solves cannot perturb the search basis.

At a parent of LP value z, every candidate with 10⁻⁴ < xⱼ < 1−10⁻⁴ gets two probes. For a feasible direction take the nonnegative LP objective increase. For certified infeasibility use the current incumbent minus z. Score each variable by max(gain₀, 10⁻⁶) × max(gain₁, 10⁻⁶). Pick the first maximum in increasing global index order. An unresolved LP error aborts the file. A time limit discards the incomplete expansion, preserving earlier examples with `optimal_valid=False`. A timeout before the first complete example fails without publishing a partial file. The [shared LP backend](../../../bnb_wm/solver/lp_backend.py) offsets HiGHS' cumulative clock on each solve.

Each `<out>/<tier>/traj_<tier>_<seed>_<idx>.npz` follows the [training loader](../../../bnb_wm/data/datasets.py). T counts recorded branching decisions. Ragged arrays have one NumPy array per step and use the repository's trusted-file pickle convention.

| Keys | Contents |
|---|---|
| `var_features`, `con_features` | Float32 [n,19] and [m,5]. A capture encoder receives the exact padded tensor from [solver inference](../../../bnb_wm/solver/neural_bnb.py#L444-L547) and splits it before the GNN. No copied feature formulas. |
| `edge_indices`, `edge_values` | Shared [edge builder](../../../bnb_wm/features.py) emits [2,E] constraint then variable indices and [E] raw coefficients. [build_pyg_data](../../../bnb_wm/data/datasets.py#L207-L263) offsets and doubles edges and computes the three edge features. |
| `action_sets`, `sb_scores`, `sb_gains`, `sb_infeasible`, `cutoffs` | Global candidate IDs, aligned float64 products, raw [k,2] gains and flags in down/up order, and the incumbent used at each parent. |
| `local_branching_label`, `branching_vars` | Index into the candidate set and corresponding global variable ID. |
| `node_ids`, `parent_ids`, `depths`, `branch_dirs` | Root ID 0, parent −1 and direction 0. Non-root directions encode the incoming fix as −1 for zero and +1 for one. IDs can have gaps. Paths follow parents, independent of heap order. |
| `dual_bounds`, `root_bound`, `primal_bound`, `norm_dual_bounds` | Node LP objectives, root objective, final feasible incumbent and (node − root)/(incumbent − root). Degenerate gaps use zero. The incumbent is an upper bound until proved optimal. |
| `next_is_leaf`, `subtree_size` | No recorded child and inclusive recorded subtree count, using the [tree links](../../../bnb_wm/data/labels.py). Both are censored when the search stops early. |
| `n_steps`, `optimal_valid`, `stop_reason`, `probe_count`, `protocol` | T, proof flag, stop reason, probe counter and versioned collection settings including instance hash and HiGHS version. |

The defaults are 300 easy and 200 medium expansions. Each file is published atomically after any requested checks. Resume operates at instance granularity, including completed time-limited prefixes. Mismatched collection settings raise an error. Use a separate directory for larger caps or a different HiGHS version. The check flag verifies newly generated files only.

## Throughput and lab sizing

| Four CPU workers, HiGHS 1.16.1 | Easy | Medium |
|---|---:|---:|
| Sum of per-file worker seconds | 164.13 | 298.95 |
| Pool wall seconds | 43.66 | 110.02 |
| Nodes per worker second | 1.950 | 0.167 |
| Draft instances × cap | 800 × 150 | 120 × 100 |
| Draft seeds | 1200–1239, 20 each | 1300–1311, 10 each |
| Per-file search time budget | 95 s | 720 s |
| Estimated four-worker hours | 4.27 | 4.98 |

Throughput divides decisions by summed per-file elapsed time including generation, compression and three graph checks. The fifth medium instance ran in a second wave. The projection divides total estimated worker seconds by four and assumes comparable hardware and behavior deeper in the tree. The two search budgets together allow about 11.28 hours at full occupancy. Startup, compression, verification, load imbalance and the final audit are extra. The [runner](../../../scripts/lab_runner.sh) defaults to a 12-hour hard timeout. Slower hardware can reduce the number of examples. Completed files survive a restart.

The draft uses shorter prefixes to cover more independent graphs. It keeps large training files under ignored `data/sb_product/{easy,medium}/`, limits CPU thread pools and puts a sampled audit in `$JOB_OUT`. The lab runner will capture the timing log. Keep the pilot separate and split new trajectories by instance before training.

## Verification and open issues

- All 370 records passed candidate-mask, product, label, parent-direction, child-bound and depth checks. Both loaders were iterated across the pilot, yielding 370 transitions and 128 paths (109 easy and 19 medium).
- For the first three nodes of each file, rebuilt PyG graphs and compared all variable logits against unblended `_encode` plus `_policy_scores` with a seed-42 model in evaluation mode. Maximum absolute error was 0 at tolerance 10⁻⁵. Replayed the first three nodes of instance 0 in both tiers with `checkpoints/retrain_v2/joint/phase4_best.pt`. Maximum error was again 0.
- `PYTHONPATH=. python -m pytest -q tests/test_collect_sb_product.py` passed all four tests. They cover known optima, best-bound order, both loaders, score alignment, graph replay, resume and interruption. `bash -n jobs/drafts/011-collect-sb-product.sh` passed.
- `PYTHONPATH=. python -m pytest -q tests` gave **495 passed, 2 failed**. Both known failures in `tests/test_dataset.py` (`test_transition_dataset_item_shapes`, `test_pyg_collate_batch`) raise `KeyError: 'depths'` at [datasets.py line 337](../../../bnb_wm/data/datasets.py#L337). This collector supplies depths and parent links.
- The first use should be policy imitation. Truncated tree size and leaf labels need censoring-aware treatment before interpreting auxiliary head results. The pilot establishes the label distribution and feature parity. Policy improvement still requires retraining and evaluation on the disjoint full-SB cache. No lab training or queue changes were made.
- The task permits new files only, so the bridge inbox status and project-state document remain unchanged.
