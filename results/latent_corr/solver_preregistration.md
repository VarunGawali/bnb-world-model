# CPU test 5 — equal-wall-time solver test of cheap deep-node branching (pre-registration)

Written 2026-12-29 before any run on the instances below. CPU only; no
training (Stage B heads as fitted, training seed 0); no tyrone/GPU jobs;
report and slides unchanged; 760000+ untouched.

Instances: medium 750061–750070, idx 0 (never used; hash-checked against the
fit/val/dev manifest before analysis). One run per arm and instance,
node limit 2,000, time limit 3,600 s, 4 concurrent workers (same load for
every arm; runs ordered slowest arm first). Per processed node: global LB,
incumbent, open nodes, cumulative ordinary LP iterations, wall time.

Arms (all: exact best-bound B&B over HiGHS, cuts off, dives off, identical
LP backend/settings; fresh encoder + v3 policy at depth ≤ 6):
| arm | below depth 6 |
|---|---|
| P0 | PC-0 (current hybrid) |
| P1 | fresh encoder + v3 at every node |
| P2 | Stage B arm A: depth-6 ancestor's (h, z) + current LP inputs → direct scorer |
| P3 | Stage B arm B: recursive copy + correction from the depth-6 anchor |
| P4 | Stage B arm C: recursive pretrained dynamics + correction |
| P5 | Stage B arm D: recursive new learned transition + correction |
Recursive arms recompute lazily along the real path from the depth-6 anchor
over (node candidates ∪ path actions), the computation validated offline; the
time includes feature preparation and propagation.

## Endpoints (% of the initial gap U0 − L0, from P0's root)
**Primary:** global LB at T = 120 s wall time.
Secondary: LB at 60 s and 180 s; normalised LB–time AUC over [0, 120 s];
LB at 500 / 1,000 / 2,000 processed nodes; LB at P0's cumulative LP
iterations at 1,000 nodes; nodes/s; encoder calls; propagation time; peak
RSS; final incumbent and gap.

## Decision rules
- **Practical (Track A):** P2 beats P0 at 120 s: mean Δ > 0, ≥ 7/10 instances,
  Wilcoxon p < 0.05. P3–P5 vs P0 reported the same way (no multiplicity claim).
- **Attribution (Track B):** P4 beats each of P3, P5 and P2 at 120 s with
  mean Δ > 0 and ≥ 8/10 instances. Otherwise no solver-level evidence for
  pretrained dynamics.
- **Fidelity:** at 1,000 nodes, share of P1's LB gain over P0 recovered by
  P2–P5 (descriptive).
- Correctness: every run certified (no uncertified prune; LB ≤ incumbent).
