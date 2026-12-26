# Branching checks and model-free root dives

23 December 2026 · Revision `ab760ea` · CPU only · No new training

## What the branching checks establish

Job 016 compares policies to strong-branching scores on cached nodes. It contains
genuine most-fractional (MF) scores. PC-0 uses directional statistics learned
during search. An offline MF score cannot establish a win over PC-0 beyond the
root. Use the `branching` group for a solver comparison on independent seeds
with a validated checkpoint. Keep the legacy `mf` row as a PC-0 alias.

The [smoke run](../../results/branching_smoke/easy.jsonl) used easy seed 0,
instance 0 and the old phase-4 checkpoint. All seven rows reached the 32-node
cap with a verified incumbent. No conclusions about speed or solution quality
follow from this check. The old checkpoint loader warned about a dropped
dynamics projection. These rows use no dynamics inference.

| Row | Policy calls | PC-0 calls | Deepest policy call |
|---|---:|---:|---:|
| hybrid_d0 | 1 | 31 | 0 |
| hybrid_d3 | 7 | 25 | 3 |
| hybrid_d6 | 17 | 15 | 6 |

The maximum depth is **inclusive**. In the shared implementation, d3 therefore
allows levels 0 through 3. The checks also confirmed zero pseudocost or SB
evaluations for `mf_true`, and 2,513 candidate PC evaluations with no probes for
`pc0`. Hybrid PC scoring is charged to total wall time and logged separately
from model time. See [run metadata](../../results/branching_smoke/easy.meta.json).

## CPU diving pilot

We used the [30 saved optima](../../results/v3/easy_mf.jsonl) for evaluation
only. The harness checks instance hashes and reference status. I reconstructed
all 180 [stored covers](../../results/diving/easy_paired.json) from their
selected indices and independently checked uniqueness, bounds, row coverage,
objective and gap against the original generated instances.

| Method | Median gap to optimum | Median time, ms | Median LPs |
|---|---:|---:|---:|
| Greedy from scratch | 9.58% | 1.51 | 0 |
| Root LP rounding and repair | 6.01% | 10.83 | 1 |
| Fix high LP values to one, k=1 | 2.46% | 72.74 | 27 |
| Fix high LP values to one, k=4 | 3.07% | 30.98 | 8 |
| Directed rounding, k=1 | 3.24% | 68.05 | 17 |
| Directed rounding, k=4 | 4.88% | 28.94 | 5 |

The [generated summary](../../results/diving/easy_paired.md) also gives means.
Each arm starts from scratch. Timings include model-free LP setup where
applicable. This is a single run with distinct work budgets. The numbers
measure neither equal-time search nor the incremental cost after a shared LP.

- **High LP values** follows the original `dive_k` rule. Fix up to k fractional
  variables per refresh to one. At the end, release the locks for a single
  greedy completion and deletion of redundant columns. The returned solution
  can be outside the path. This is a valid global primal heuristic.
- **Directed rounding** takes the most fractional free variables and rounds
  to nearest with ties up, forcing one if zero would remove the last covering
  option. At each LP refresh it repairs under current locks. Keep the cheapest
  cover seen, including stopping at the root. Limit the path to 16 fixings.
  This is an optional control for future learned directed choices.
- These families differ in direction, path length, repair opportunities and
  whether the final solution must respect locks. Cross-family differences
  cannot be attributed to any one of those choices.

For the original dives, k=1 beat k=4 on 15 instances, tied on 3 and lost on
12. Their mean paired gap difference was −0.39 percentage points, with a
descriptive 95% bootstrap interval of [−1.21, +0.42]. The k=4 dive beat root
rounding on 22 instances, tied on one and lost on seven. Keep the root
incumbent in a live search. In the directed family k=1 beat k=4 on 17,
tied on 11 and lost on two. Its mean difference was −1.72 points
[−2.64, −0.91]. Intervals use the 2.5th and 97.5th percentiles of 20,000
paired instance resamples of the mean difference, NumPy default_rng(0)
reset per comparison, using the saved record order. These are exploratory.

## Next decision

Use the original k=4 rule as the practical low-cost comparator and k=1 as a
quality comparator. For a causal test of dynamics, also match the directed
arm's candidate set, fixings budget, LP refreshes and repair opportunities.
Compare a direct scorer against the same inputs plus imagined states.

A ranking pilot can use two shortlisted variables, both directions and stop.
For completion costs C and parent baseline B, keep the retained improvement
u = max(0, 1 − C/B). Within each parent use only pairs with u_i > u_j and
minimize (u_i − u_j) times softplus(score_j − score_i). Average within
parent and then within instance. Do not label missing continuations as
failures. Tied all-zero parents supply no ranking gradient, so report their
frequency and validate a separate stop threshold on held-out instances.
Retain the squared-error probe as a comparison. No outcome labels were
collected for alternative actions in this pilot.

## Reproduce

Python 3.12.14, NumPy 2.3.5, HiGHS 1.16.1, one worker. Use fresh output paths.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/dive_baselines.py --tier easy --seeds 0 2 3 --n_instances 10 \
  --workers 1 --ks 1 4 --directed-fixes 16 --reference results/v3/easy_mf.jsonl \
  --out results/replay/easy_paired.json
python tools/run_benchmark.py --group branching --tier easy --seeds 0 \
  --n_instances 1 --time_limit 10 --node_limit 32 --workers 1 --device cpu \
  --checkpoint checkpoints/highs_retrain/phase4_final.pt --save_solutions \
  --out results/replay/branching.jsonl
```
