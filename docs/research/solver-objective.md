# CutWorld | A measurable objective for the final solver

30 December 2026 · Proposed evaluation and retrospective medium-panel analysis

**Goal.** Reduce the wall time to reach a specified, solver-certified solution quality on unseen Set Cover instances, relative to single-thread default SCIP. Preserve exactness, solution quality and resource limits. Demonstrate separately that acting on predicted child states improves this result over the strongest cheaper policy.

## What we can measure now

[Script](../../tools/time_to_quality.py) · [Output including each paired target](time-to-quality.txt) · [Original diving study](../../results/latent_corr/dive_medium_analysis.txt)

For these positive-cost minimisation instances let U be the best feasible cost and L the greatest valid lower bound seen so far (at least zero). Use the same gap G=100(U−L)/U for both solvers, 100 before a feasible solution exists. Do not compare different solver-native normalisations. Integrate the last observed gap forward up to 300 s. Time-mean gap equals the area under this curve divided by 300. Earlier improvements lower this metric. The first recorded event with G≤q is the hit time. For a miss report failure and cap its contribution to the mean at 300 s.

Run `python tools/time_to_quality.py` to replay the 30 controlled medium diving-study rows and ten existing matching SCIP rows. The script checks instance hashes, thread flags, parent basis for our solvers, panel completeness, time order and bound consistency. These checks do not independently validate mathematical certificates. The threshold analysis is exploratory. The original preregistration stands.

| Solver | Final gap | Time-mean gap | 15% hits | Mean capped seconds to 15% | Mean process peak MiB |
|---|---:|---:|---:|---:|---:|
| SCIP | 15.94% | 18.69% | 2/10 | 258.10 | 1,201 |
| PC-0 + LP diving | 12.97% | 14.47% | 7/10 | 147.12 | 3,155 |
| A-3 | 12.52% | 14.68% | 9/10 | 121.90 | 3,733 |
| A-3 + LP diving | 10.55% | 12.27% | 10/10 | 37.93 | 3,549 |

Against each instance's own final SCIP gap, A-3 with diving matched or improved that gap on 10/10. Median first recorded times across instances were 16.00 s for A-3 with diving and 297.82 s for SCIP. The matching lower bound was reached on 10/10, the matching feasible cost and bound together on 6/10. Neither solver proved optimality. The per-instance target is defined by SCIP's endpoint and inherently favours a late SCIP crossing. Do not convert those medians into a solve speedup. All 10 instances reached 20% under both systems, in mean 5.71 s and 68.29 s respectively, an easier goal where PC-0 with diving also takes only 5.95 s.

**Timing limitations.** These are warm solve clocks, with model loading and input preparation outside the clock. Runs were isolated but SCIP rows came from an earlier session. Logs are sampled at events, not continuous. The CutWorld harness retains only the first entry per node count, so an incumbent during the root dive may be seen a node later. SCIP samples solved nodes and incumbent events. Ignore events beyond 300 s for the strict trace, even if termination bookkeeping takes longer. Peak RSS is a process high-water mark including runtime libraries and warm-up. This panel supports a time-to-gap advantage on this generator and exposes higher memory use. It cannot establish lower resource consumption overall or isolate a gain from dynamics.

## Freeze the next test before touching a fresh panel

- **Easy.** Primary endpoint is time to certified optimality. Require identical optimal costs, report solved fraction and capped time including failures.
- **Medium and hard.** Primary endpoint is time-mean certified gap over 300 and 600 seconds, respectively. It needs no best-known reference and includes slow startup. Use 15% on medium as a secondary engineering target, selected using this panel. Choose any hard threshold on separate development data before confirmation. Always show hit counts and capped times together.
- **Guardrails.** Report final gap, incumbent cost, time to first feasible solution and primal integral. Define a tolerable paired incumbent deterioration before collecting data. Insignificance does not establish equivalence. Use identical CPU limits, no overlapping jobs and a common memory cap. Report CPU-seconds to target, peak RSS, model loading, warm solve time and end-to-end time separately. Claim lower memory use only if measured. Include all preprocessing, solver setup, feature extraction, inference, transfers, probes and verification in the end-to-end clock. Preserve every incumbent event.
- **Controls.** Run default SCIP, A-3 + LP diving, a direct sibling-gain scorer + the same diving, and the planned latent system + the same diving. Include planning disabled using identical learned weights. Compare on identical hashes, blocked random order and independent instance seeds. Pair by instance, average timing repeats within instance, and report intervals with multiplicity correction across the declared comparisons. Prior results guide design only.
- **Attribution.** Beating SCIP demonstrates system performance. Improving upon A-3 plus diving and matched direct scoring, with a loss of that improvement when planning is disabled, tests whether the world model contributes. A method can clear the first bar while missing the second.

## How the controller can earn its cost

[Prediction targets](dynamics-objectives-and-planning.md) and [Stage 1](../../results/latent_corr/stage1_medium_analysis.txt) motivate a parent-only intervention. At every eligible parent use the current A-3 decision unless a cheap controller expects a better time-quality trade. Before any hypothetical child LP, forecast six directional gains for the top three, propagate only if the second query can change the first decision, then solve only the chosen search branches as usual. Predictions never close a node or tighten a certified bound.

A local decision target is the reduction in gap area over a common remaining horizon relative to A-3, measured in percentage-point seconds. On sampled identical starting states compare complete continuations with the same LP diving and elapsed budget. Include the prediction delay in each rollout. If forecasting a gross benefit with cost removed, charge the area lost by delaying the baseline curve once. Never charge model time twice. A controller seeing a new parent must estimate the benefit from parent features only. If a gate requires the full model output it can save only later computation. Include random gates at the same call frequency and an always-on rule. No clairvoyant selector is an online baseline.

Use the directional gains and next-action losses as dense training signals. Evaluate local usefulness first with small paired rollout samples, then test the actual policy over complete searches. The earlier isolated-root and macro-action nulls warn against treating noisy single-action rollout labels as a reliable reward. A model adding 0.5 points of **bound closure** could afford around 1.33–1.43 ms/node against historical A-3 at 300 s. That estimate is for a different endpoint and a solver without diving. Recompute the allowance for the time-mean gap by delaying the A-3-plus-diving trace at the actual call sites and measuring area lost. Use real timed runs to confirm it.

### Initial cost sensitivity on A-3 with diving

As a first approximation shift each event at node count n from time t to t + n × added latency, then recompute the 300 s integral. This charges every processed node, holds the tree and dive schedule fixed, and loses events pushed beyond the horizon. It does not simulate policy changes or extra time-based scheduling. Mean time-averaged gap penalties across the ten instances were 0.043, 0.086, 0.165 and 0.240 percentage points at 0.5, 1, 2 and 3 ms respectively. At 1 ms the range was 0.062–0.128. This is the improvement over the delayed baseline needed to tie the original baseline in this simulation. A model's improvement in fixed-node lower-bound closure is not directly comparable to these numbers.
