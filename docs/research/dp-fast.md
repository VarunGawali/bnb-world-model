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
