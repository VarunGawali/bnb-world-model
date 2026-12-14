# Linear-space re-score of the 99 real-child parents

14 December 2026 · descriptive replay, no retraining, no solver or config change

**Question.** The real-child score summed log1p(work) predictions over the two
children (log of a product). Does aggregating in linear work units,
1 + expm1(S_left) + expm1(S_right), close the gap to the policy?

**Answer: no.** The log aggregation is not what hurts. The size and cost-to-go
heads carry almost no information about which *candidate* in a shortlist
creates more work, so neither aggregation can rank candidates.

## Method

- `tools/linear_work_rescore.py` replays the saved experiment
  (`results/real_child/easy_scoring_variants.json`): same 20 instances, same
  99 parents, same five-candidate shortlists. Every MF work label and every
  saved `real` composite score reproduced exactly (max abs diff 0.0).
- Per real child it records the S (subtree size) and C (cost-to-go) head
  outputs, then scores candidates by predicted work (lower wins). No child
  was infeasible in this sample.
- Calibration: per-child linear fit of log1p(true count) on the head output,
  fitted leave-one-instance-out, plus a heteroscedastic lognormal term
  exp(mu + sigma(mu)^2/2). A constant variance correction cannot change a
  ranking (it scales both totals equally), so only the heteroscedastic part matters.
- Intervals: 95% instance-clustered bootstrap (20 clusters, 10k resamples).
  W/L/T = parents where the method's choice needs less / more / equal work
  than the joint-v2 policy's.

## Results (joint-v2 checkpoint)

| Score | Mean regret [95% CI] | vs policy [95% CI] | W / L / T |
|---|---:|---:|---:|
| Policy (reference) | 19.94 [8.9, 32.9] | 0 | — |
| Imagined composite (saved) | 26.52 [16.1, 38.1] | +6.58 [−0.5, +13.6] | 18 / 46 / 35 |
| Real composite (saved = replayed) | 23.29 [12.7, 35.2] | +3.35 [−3.6, +10.6] | 21 / 39 / 39 |
| S, log sum | 22.03 [11.7, 34.3] | +2.09 [−3.7, +7.6] | 20 / 42 / 37 |
| **S, linear** | 24.04 [13.1, 36.6] | +4.10 [−1.5, +10.4] | 20 / 43 / 36 |
| S, linear + calibration + variance | 23.35 [12.7, 35.8] | +3.41 [−1.6, +8.7] | 21 / 42 / 36 |
| C, log sum | 21.98 [11.6, 34.2] | +2.04 [−3.7, +7.5] | 20 / 40 / 39 |
| **C, linear** | 24.41 [13.4, 36.9] | +4.47 [−1.2, +10.7] | 20 / 42 / 37 |
| C, linear + calibration + variance | 23.67 [13.0, 36.0] | +3.73 [−1.3, +8.9] | 21 / 41 / 37 |
| True child counts, log sum (ceiling of the bug) | 0.56 [0.1, 1.2] | −19.38 | 51 / 0 / 48 |
| True child counts, linear | 0.00 | −19.94 | 53 / 0 / 46 |
| SB product (oracle LP gains) | 15.52 [8.0, 24.3] | −4.42 [−15.2, +3.1] | 25 / 19 / 55 |

The other two checkpoints show the same picture (full table in
`results/linear_rescore/easy_summary.md`).

## Why

- **The log bug costs ~0.6 nodes here.** With perfect child counts, log-sum
  aggregation has regret 0.56 vs 0.00 for linear. On these shortlists the
  lopsided-split case is rare enough not to matter.
- **The heads track parent difficulty, not candidate choice.** For joint-v2,
  corr(S prediction, log1p true child count) is 0.69 across all children,
  but after removing each parent's mean per fixing direction it is −0.02
  (C: −0.03). Mean within-parent Spearman between linear predicted totals and
  true work is −0.03. The between-parent signal is real; the within-parent
  signal that a branching decision needs is absent.
- Linear aggregation is slightly *worse* than log-sum. That is consistent with
  noise: expm1 amplifies errors in the largest child prediction.

## Implications

- Fixing the aggregation is still correct for deeper backups, but it will not
  rescue the current scores.
- The work heads need a within-parent training signal: counterfactual children
  per candidate with a ranking loss (decision protocol step 1 in
  `tree-value-backups.md`). Trace labels only supervise the chosen branch.
- 99 parents from 20 instances is small; every model-based score's CI against
  the policy includes zero except the imagined composite's near miss.
