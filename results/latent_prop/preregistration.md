# CPU test 3 — latent propagation through the B&B tree (pre-registration)

Written 2026-12-29, before any Phase A data on the instances below. Exploratory
engineering gates, not confirmatory claims. No training, no GPU/tyrone jobs,
report and slides unchanged; reserved instances 760000+ untouched.

## Motivation (from CPU test 2)
At 1,000 medium nodes, v3 at every depth closes 26.9% of the initial gap vs
25.7% for the depth-6 hybrid (10/10 instances; +1.04 pp at matched LP
iterations), but costs 411 s vs 87 s; the encoder is 89% of that time. Can the
dynamics model supply the deep-node representations more cheaply?

## Facts fixed before the run
- Checkpoint: `checkpoints/v3/joint/phase4_best.pt` (same encoder/policy as all
  v3 results). Its dynamics was trained in Phase 3 (job 013) on **true
  root→leaf parent→child paths** of the product-SB trajectories (≤ 100 medium /
  ≤ 150 easy expanded nodes per instance, encoder frozen), then Phase 4 joint
  with 0.5 L_dyn. So it is a branching-transition model with the v3 encoder,
  but deep transitions (depth > 6, what we need) are rare in its training data.
  The dive-trained `v3dive2` dynamics is not used here.
- Costs, one process, medium (V = 1,000, H = 128, 50k edges): encoder
  200–215 ms, full-V dynamics step 5–35 ms (first call slower), policy head
  0.9 ms; lazy chain 2.4 / 4.1 / 6.9 / 12.6 ms at k = 1 / 2 / 4 / 8 (smoke,
  ~143 candidates per deep node). Policy head and
  `_VarDynamics` are per variable given z, so predictions are computed only
  for candidate + path-action rows (exact; checked in-run).
- Break-even (rough, from the trackb pilot 2,000-node hybrid traces): the
  hybrid gains ≈ 0.84 pp from 250 more nodes and ≈ 1.56 pp from 500. Full v3's
  +1.16 pp is therefore worth ≈ 30–35% more hybrid wall time (≈ 30 s per 1,000
  nodes under 4-worker load, ≈ 40 ms per deep node). A method recovering a
  fraction f of the gain must cost less than ≈ f × 40 ms per deep node
  (4-worker load; ≈ f × 22 ms single-process). Full-V dynamics (35 ms single)
  cannot meet this for f ≤ 1; lazy row-wise propagation is required.
- Memory: lazy propagation stores per open node only a reference to its
  refresh ancestor's (h, z) (0.51 MB fp32, shared by its subtree), its token
  history and the path actions, so storage scales with refreshes, not open
  nodes.

## Phase A — offline diagnostic (`tools/latent_prop_offline.py`)
Instances: medium 750051–750060 (fresh, hash-disjoint; 750050 was used for a
150-node smoke test seen before this file was committed, so it is excluded), 1,000 nodes, reference
trajectory = full v3. Every processed node at depth ≥ 7; ancestral distances
k ∈ {1, 2, 4, 8, 16}. Arms: fresh (ref), copy, dynz (copied h + predicted z),
dyn, noise (copy + matched-norm random residual), PC-0. All arms see the same
exact candidate set (the node's fractional variables). Exact product SB on
every candidate at 1 in 10 nodes (isolated probes; closed child gain capped
at incumbent − bound).
Metrics per node: top-1 agreement with fresh, top-5 overlap, Spearman over
candidates, cosine(h, h_fresh) and cosine(z, z_fresh), SB regret
1 − SB(choice)/SB(best) on sampled nodes, lazy propagation time per k.
Statistics: per-instance means, paired Wilcoxon over the 10 instances.

**Gate A (all, at k = 4; k = 2 and 8 reported):**
1. dyn top-1 agreement ≥ copy + 5 pp, and dyn > copy on ≥ 8/10 instances;
2. dyn SB regret < copy SB regret (instance means, ≥ 7/10);
3. dyn > noise on top-1 agreement (≥ 8/10) — attribution to learned dynamics;
4. dyn SB regret closer to fresh than to PC-0 (dyn recovers ≥ 50% of the
   PC-0 → fresh regret gap);
5. lazy propagation ≤ 10 ms per deep node (single process) at k = 4.

Outcomes and actions:
- Gate A passes → Phase B with dyn, copy and noise.
- copy alone recovers ≥ 50% of the PC-0 → fresh regret gap but dyn does not beat
  it → report honestly as a non-world-model speedup; Phase B with copy only as
  an engineering control; the world-model direction moves to policy-preserving
  dynamics training (frozen v3 encoder + policy; embedding + policy-distillation
  + ranking + multi-step losses) — needs the user's go-ahead (training).
- neither recovers ≥ 50% → stop latent propagation for the current checkpoint;
  same training proposal.
"Exact LP feature updates" (arms D/E in the design) need a learned fusion of
exact features into predicted embeddings; the frozen v3 policy has no such
input, so they are deferred to the training step. Here exact information =
the identical candidate set for every arm.

## Phase B — integrated solver (only if Gate A passes; pre-registered now)
Configurations, all v3 at depth ≤ 6 with fresh encodes, best-bound, 1,000 and
2,000 nodes, medium 750061–750070:
hybrid (PC-0 below 6), full v3, copy-K, dyn-K, noise-K for K ∈ {2, 4, 8}
(re-encode when ancestral distance to the last real encode reaches K; never by
processing order). Measured: LB at fixed nodes, at matched ordinary LP
iterations, at matched wall time (encoder, dynamics, storage included), peak
memory, encoder calls, decisions differing from fresh v3 / PC-0.
**Gate B (primary, at matched wall = the hybrid's wall at 1,000 nodes):** best
dyn-K beats the hybrid (mean > 0, ≥ 7/10, Wilcoxon p < 0.05) AND beats copy-K
and noise-K at the same K. Secondary: dyn-K recovers ≥ 50% of full v3's fixed-node
gain over the hybrid. Correctness: every run certified (no uncertified prune).

## Caveat recorded now
The speedup argument is CPU-specific. On a GPU the encoder may be cheap enough
that full v3 is affordable without dynamics; a GPU timing of the encoder is
required before any claim (lab PC, only when the user allows).
