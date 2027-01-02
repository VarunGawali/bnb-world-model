# CPU test 4, step 2 — multi-step and depth-6-anchor correction (pre-registration)

Written 2026-12-29 before any multi-step evaluation. Separate exploratory
experiment; the step-1 verdict (screen failed on dyn+G vs copy+G, 7/10) stands.
CPU only; encoder, pretrained dynamics and policy frozen; no tyrone/GPU jobs;
report and slides unchanged; 760000+ and 750061–750070 untouched. Dev
instances 750051–750060 have informed several design choices and are
development data, not confirmation.

## Stage A — existing one-step-trained heads applied recursively (no new tuning)
Heads: refits of the step-1 chosen configurations with the same seeds
(copy+G KL T=1 λ=0.1; dyn+G KL T=2 λ=0.1; direct scorer KL T=1), checked to
reproduce step-1 dev numbers, plus one new one-step-trained arm D with the
same loss as dyn+G and no hyper-parameter search. 3 training seeds each.

For a target node n (depth ≥ 7) with anchor A at ancestral distance k
(path A = P0, …, Pk = n) — A's real (h, z) and real token history are the
only encoder outputs used; every later state is the arm's own output
(checked: no fresh intermediate embedding, latent or token enters a rollout).
Every arm sees the same observations: at each path node P_j the exact LP
inputs of the rows it updates, their change vs P_{j−1}, the action
indicator, direction and objective change (all available in the solver).
- A  fixed-anchor direct scorer: MLP(h_A,i, z_A, obs at n).
- B  recursive copy + G: ĥ_j = ĥ_{j−1} + G(ĥ_{j−1}, obs_j), ĥ_0 = h_A.
- C  recursive dynamics + G: ĥ_j = G(F(ĥ_{j−1}, a_j, z-chain), obs_j) with
     the frozen pretrained transition F (z-chain from z_A and A's token history).
- D  learned transition from scratch + G: ĥ_j = G(T(ĥ_{j−1}, a_j, dir_j), obs_j),
     T and G trained jointly (one step), no pretrained dynamics.
- E  fixed anchor + G: ĥ = h_A + G(h_A, obs at n) (no recursion).
- refs: fresh v3, PC-0, uncorrected copy and dynamics.
Policy = frozen v3 head on (ĥ, z_A) for B–E. Rows updated = candidates of n
∪ path actions (per-row ops, exact).
Horizons k ∈ {1, 2, 4, 8, 16} and the depth-6 anchor (A = ancestor at depth
6, k = depth − 6).

Metrics: instance-mean SB regret on Phase A's sampled nodes and recovery
(PC-0 0.485 → fresh 0.151, ratio of means); top-1 agreement; Spearman over
candidates; centred logit error; h MSE vs fresh rows; per-node compute
(single thread: observation slicing, propagation, correction, policy) for
incremental (one step per node, stored corrected rows) and lazy (recompute
from anchor) execution; memory per open node.

**Screen (all must hold for a world-model claim):**
1. C recovers ≥ 70% at k = 8;
2. C recovers ≥ 60% with the depth-6 anchor;
3. C − B ≥ 5 pp recovery at k = 8 and at the depth-6 anchor;
4. C has lower SB regret than the best of {A, B, D, E} at k = 8 on ≥ 8/10 dev
   instances (and the same at the depth-6 anchor);
5. per-node cost within the break-even budget (≈ 21–24 ms/node at 4-worker
   load for full recovery; measured incremental cost reported).
Outcomes are interpreted with the user's table: C wins → pretrained dynamics
supported; D wins → transition learning useful, dynamics needs redesign;
B wins → observation-conditioned recurrence; A/E win → embedding reuse is
enough; all degrade → missing graph interactions / multi-step training.

## Stage B — multi-step-trained correctors (proposed only, not run here)
If Stage A degrades with k: unrolled training on fit/val instances,
corrected intermediate states fed forward, fresh embeddings only as
supervision, identical unrolled training for B, C, D, E; same screen on dev,
then an integrated equal-wall-time solver test on 750061–750070 against the
hybrid and the strongest matched control.

## Addendum (2026-12-29, before any Stage B result)
**Stage A bug.** The step-1 heads were fitted on fractional candidate rows
only, where 9 of the 21 inputs are constant (sd ≈ 1e-6). Rollouts also pass
rows that are integral at intermediate nodes (and branched variables) through
G; after standardisation their inputs are ±1e6 (audit: residual norm ≈ 3·10⁴
vs real ‖h‖ ≈ 8 at step 1). Stage A's B, C, D numbers at k ≥ 2 are therefore
contaminated (C partly masked by the dynamics' LayerNorm); A and E only use
target candidates and are valid. Stage A's verdict is kept as recorded, with
this caveat.

**Stage B as run (`tools/latent_corr_stageB.py`).** Training samples: 1,620
fit / 360 val paths of 8 steps (180 / 120 per instance), rows = candidates of
every path node ∪ branched variables; standardisation over all those rows
(sd floor 0.01). Arms A, E, B, C, D as before plus **R = frozen randomly
initialised dynamics, same architecture, + the same G** (pretraining
control). Every non-A arm ends each step with a learnable LayerNorm (init
scale/shift from real embeddings). Loss per visited step: T²·KL(fresh ‖ pred)
over that node's candidates (T = 1, primary) + λ_h·normalised MSE to fresh
rows (auxiliary). λ_h ∈ {0.1, 1} chosen per arm on validation top-1 agreement
at steps 4 and 8 (seed 0), then seeds 1–2. Curriculum horizons 1, 2, 4, 8
(epochs 1, 1, 1, 2), Adam 1e-3, 8 samples per step — identical for all arms.
Thresholds unchanged from the screen above; additionally reported: C vs R,
state and residual norms, logit magnitude, per-step cost; k = 16 as
extrapolation only.
