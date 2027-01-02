# Faster frozen reranking and a directional check

This is a follow-up to the failed DP runtime gate. The original confirmation
and production configuration stay unchanged. No refit or change to the
threshold, the A-3 shortlist, LP certificates or pruning.

## What changed

DPfast uses an optional C++17 kernel for binary covering matrices. It
accumulates row activities and column prices in one traversal, scatters
deficits for all candidates together, computes pressure only for priced
rows, and pools the hidden units as they are computed. It keeps NumPy's
partition for boundary ties and the original structural features and dense
head. The scorer passes through only the shortlisted inputs for double
precision conversion. The original DP arm remains available.

DPcheck compares the two numerical paths on the same shortlist, requiring
agreement of the final thresholded choice and gains within absolute 1e-10
plus relative 1e-9. It also counts shadow choices with the contrast a set
to zero. Before clipping, the product is exp(2m) − 2ε exp(m) cosh(a) + ε².
Thus even a large directional difference need not change ranking. This
check keeps the offset, floor and threshold. It tests inference sensitivity
only. It cannot measure the effect of directional supervision during
training or establish a contribution from latent dynamics.

## Evidence available here

Two sets of 100 paired child LP states on medium training instances
1600 and 1601, one thread, parent basis, freshly solved before each path,
alternating which path goes first. Two warm-ups per instance excluded from
timing. Random same-shape parameters, artificial 277 inputs and three
most fractional candidates. The LP states are real. All decisions matched,
maximum absolute gain difference below 5e-13. Mean times in ms follow.

| Seed | NumPy | Native | Native p90 |
| --- | ---: | ---: | ---: |
| 1600 | 1.163 | 0.409 | 0.495 |
| 1601 | 1.211 | 0.419 | 0.510 |

See results/interventions/dp_kernel_probe.jsonl. Includes structural
features, entity work, dense head and threshold. Excludes setup, extraction
of the shortlist and the rest of the solver. These numbers cannot pass a
deployment gate.

The previous eight solver traces show +5.94 s wall, +1.55 s LP and 3.14 s
in reranking at 2,000 nodes. Even granting all recorded reranking time
at the start and holding all other times fixed gives −0.204 points on
average at A-3's 2,000-node time, capped at the last recorded node.
This is a sensitivity calculation on truncated traces. Seed 750504
alone adds 13.20 s of LP time vs 12.42 s net across all eight. Keep every
seed. Timing interference and run variability remain possible.

## Reproduction

From the repository root with project dependencies, pybind11, Python
headers and a C++17 compiler installed, on one idle CPU machine, run

    export PYTHONPATH=.
    sh tools/build_dp.sh
    python -m pytest -q tests/test_dp_kernel.py
    python tools/dp_speed.py --seed 1600 --pairs 100
    python tools/dp_speed.py --seed 1601 --pairs 100
    python tools/dp_replay.py results/interventions/dp_confirm.jsonl

The training workspace with the original untracked weights and statistics
can run the complete check with

    sh tools/check_dp_fast.sh

The script checks dependencies, builds locally, verifies on 500 nodes
of seed 1600 and runs A3, DP and DPfast in shuffled order on the original
eight seeds. It resumes by output prefix. Use a fresh prefix as its first
argument after code or artifact changes. Compare per-node bound, incumbent,
open count and iterations and total override count before interpreting time.
Report total wall, LP seconds and inclusive reranking cost separately.
Normalisation uses the best incumbent among the replayed arms, which can
differ from the earlier panel including exact SB3. This is a replication
on seen instances. Require further independent equal-time evidence before
changing production. If the compiled arm preserves DP, its benefit remains
attributable to learned strong branching. A world-model claim still needs
a matched direct comparison.

## Result in the checkpoint environment (2 January 2027)

Run of `sh tools/check_dp_fast.sh`:
- C++17 kernel built with pybind11 3.1.0, installed in the cloud
  environment only.
- `tests/test_dp_kernel.py`: 9 pass.
- Outputs: `results/interventions/dp_fast_replay.{check.jsonl,jsonl}` and
  `dp_fast_replay_summary.txt`.
- Original DP confirmation results are unchanged.

**Numerical equivalence with the trained policy:**
- `DPcheck`, seed 1600, 500 nodes: 485 reranked nodes, max |gain
  difference| **1.3e-15**, zero choice mismatches (asserted at every
  node).
- On all 8 seeds, the DP and DPfast logs (nodes, bounds, incumbents, open
  nodes, LP iterations) are **identical**, as are rerank and override
  counts.
- DPfast makes exactly DP's decisions. Its search quality is DP's
  fresh-instance confirmation: +0.39 at 1,000 nodes, 8/8; +0.375 at
  matched work.

**Directional audit:**
- Zeroing the directional contrast a changes **3 of 485** decisions
  (0.6%).
- DP's decisions are driven almost entirely by the magnitude m, not by
  directional asymmetry.
- This is an inference-sensitivity result only.

**Overhead** (same 8 seeds, one process at a time; these seeds are no
longer fresh):

| | Reference DP | DPfast (native) |
|---|---|---|
| ms per deep node (range over seeds) | 1.57–2.08 | **0.64–0.84 (mean 0.72)** |

- Against the gate: **0.72 ms < 1 ms**, and the quality pass is ≥ +0.35.
  So DPfast **meets the pre-registered conditional allowance** (≤ 1 ms
  with +0.35). It does not meet the 0.5 ms primary target.
- Caveat: the implementation was changed after the confirmation. Decisions
  are provably identical, so no outcome selection is involved, but the
  timing is on previously used seeds.

**Equal wall time (DPfast vs A-3, at A-3's 2,000-node time):**

| Metric | Mean | Positive seeds |
|---|---|---|
| wall difference | +3.06 s | 7/8 |
| LP-time difference | +1.16 s | 6/8 |
| rerank time | 1.43 s | 8/8 |
| fixed-node Δ @1,000 | +0.369 pp | 8/8 |
| **equal-time Δ** | **−0.212 pp** | 3/8 |
| equal-time Δ with all rerank time credited free | −0.055 pp | 5/8 |

- At equal time DPfast still loses slightly. Even with zero inference
  cost it would roughly tie.
- The remaining deficit is mostly **LP time**: DP's trees need about 1.2 s
  more LP time per 2,000 nodes, at similar iteration counts (earlier
  matched-work check).
- Practical acceleration is therefore not established.

## Follow-up on LP time

The earlier attribution of the remaining deficit to more expensive LPs
in DP's trees is premature. Reproduce the descriptive check with
`python tools/dp_lp_audit.py`. The audit checks instance hashes, basis
mode, thread reports, node completeness and node-indexed search logs
across the original confirmation and the replay. See
`results/interventions/dp_lp_audit.txt`.

At 2,000 nodes the 3.060 s excess splits into 1.432 s reranking,
1.155 s LP and 0.472 s elsewhere. Pricing the extra iterations on each
seed at A3's average LP seconds per iteration accounts for 0.096 s.
The residual 1.059 s mixes work per pivot, LP setup and machine effects.
LP time includes bounds and basis installation. It excludes extraction
of the returned solution. Aggregate logs cannot identify the mechanism.

* Mean absolute LP differences are 2.815 s for DPfast vs A3 and
  2.691 s for DPfast vs DP on identical logged searches. Repeating A3
  itself across the two studies gives 2.591 s. These are descriptive
  controls because cache conditions can also differ between implementations.
* Seed 750501 adds 9.418 s of LP time, exceeding the total net difference
  across all eight seeds. The leave-one-out mean ranges from −0.025 to
  +2.147 s. All eight remain in the analysis.
* At shared, untruncated times of 15, 20, 25 and 30 seconds, DPfast
  averages −0.078, −0.091, −0.124 and −0.068 points vs A3 respectively,
  winning 3/8 each. These post-hoc endpoints are correlated.
* The directional shadow check removes the contrast from a product
  that is nearly invariant to that contrast by construction. It gives
  no evidence about predicting simplex cost.

### Paired diagnostic in the checkpoint workspace

Run on an idle CPU with the previous software and frozen artifacts.

    PYTHONPATH=. python tools/dp_lp_pairs.py > /tmp/dp_lp_pairs.jsonl

The script captures both policies' bounds and parent bases, checks each
2,000-node log against the archive, then replays the recorded LPs
without inference on two separate persistent backends. It alternates
which arm solves first, repeats with reversed order and backend allocation,
and aborts on a rejected basis, cold retry, status, objective or cumulative
iteration mismatch. Positive deltas mean DP takes longer. Use each seed
once by averaging the two orders. This estimates an intrinsic sequence
cost under interleaving, distinct from deployment time. Only the
`--smoke` control on two identical nine-LP streams has run here.
No learned cost target is justified yet. Even a repeatable excess must
also be avoidable by a choice made before branching, with sufficient bound
progress preserved to pay for predicting it. The corrected near-tie
screen previously found only 1.16% iteration savings over strong branching.
