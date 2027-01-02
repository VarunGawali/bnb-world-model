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

## Addendum (2026-12-29, before any controlled run): controlled timing rerun (CPU test 5b)

Reason: in the registered 4-worker run, wall time was confounded by load.
Pre-launch diagnosis on dev instance 750050 (600 nodes, not a test instance):
numerical libraries were not thread-limited (only `torch.set_num_threads(1)`),
so 4 workers oversubscribed 4 CPUs. Under 4-way load with default threads,
P2 took 105–109 s (propagation 13–14 ms/deep node). With OMP/MKL/OpenBLAS at
1 thread it took 36–45 s (1.1–1.2 ms). The hybrid under the same default
load took 62–64 s. Alone, P2 took 32 s and P0 38 s.

Protocol (registered results in `solver_medium.jsonl` left untouched):
- Arms P0, P2, P3, P4, P5 (full v3 omitted).
- One process at a time, a fresh process per run.
- PyTorch (intra- and inter-op), OpenMP, MKL, OpenBLAS, NumExpr and HiGHS
  all set to 1 thread.
- Arm order shuffled per instance with `random.Random(seed)`.
- Identical warm-up per run: a 10-node solve of 750050 with the same arm.
- Time limit 180 s, node cap 20,000.
- Instances: 750061–750063 first as a timing diagnostic, then 750064–750070.
- Endpoints, statistics and rules unchanged: primary LB @ 120 s; attribution
  P4 vs P3/P5/P2; practical rule P2 vs P0.
- Added profiling: shallow encoder, shallow/deep observation construction,
  token prefix, feature tensors, path reconstruction, head inference,
  leaf-probability head, LP, PC scoring, process CPU vs wall.

Output: `results/latent_corr/solver_medium_controlled.jsonl`.
