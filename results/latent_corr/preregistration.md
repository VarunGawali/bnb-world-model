# CPU test 4, step 1 — one-step observation-corrected variable rows (pre-registration)

Written 2026-12-29 before any correction head is fitted. Exploratory
engineering screen. CPU only, small heads; v3 encoder, dynamics and policy
frozen; no tyrone/GPU jobs; report and slides unchanged; 760000+ untouched;
750061–750070 kept for the later integrated test.

## Question
Phase A showed that one tree step already breaks v3's ranking (copy recovers
47%, dynamics 49% of the PC-0 → fresh SB-regret gap; a perfect selector between
the two only 68.5%, and 36.3% at k = 4 — verified). Can a small learned
correction from the child's exact LP observations produce a new ranking that
recovers ≥ 50%, and does the dynamics prior help beyond a copied prior?

## Data (`tools/latent_corr_collect.py`)
Full-v3 trajectories, 1,000 nodes, medium: fit 1300–1308, validation
1309–1311 (instance idx 0; v3's own training instances), development
750051–750060 (replays of Phase A; SB probes joined by node id after checking
the fresh choice and candidate set). Per node: fresh h (fp16), z, the
encoder's exact input features, raw LP objective, tree metadata, one-step
dynamics prior (lazy rows) from the parent's fresh state.

## Arms (one step, parent freshly encoded)
Per candidate row i of the child (its exact fractional set C):
observations O'_i = child's dynamic encoder inputs (at-lb, at-ub, basis,
normalised reduced cost, x, fractionality, tight-row fraction, local lb, ub),
ΔO_i = O'_i − parent's O_i, action indicator (i = branched variable),
direction, and the normalised parent→child objective change.
- copy, dyn: uncorrected priors (no training; sanity vs Phase A).
- copy+G, dyn+G: h'_i = b_i + G(b_i, O'_i, ΔO_i, action) with the same
  bottleneck MLP (zero-initialised output), policy = frozen v3 head on
  (h', z_parent). Identical width, data, epochs, seeds.
- LP-only scorer: MLP(O', ΔO, action) → score (no embeddings).
- cached+LP direct scorer (Gupta-style): MLP(h_parent_i, z_parent, O', ΔO,
  action) → score, parameter count matched to G.
Losses: corrected arms with (a) reconstruction only (MSE to fresh child rows)
and (b) T²·KL(teacher ‖ student) over C + λ·reconstruction; direct scorers
with KL. T ∈ {1, 2}, λ ∈ {0.1, 1} chosen on validation agreement, separately
per arm. 3 training seeds per arm; metrics averaged over seeds.
Diagnostic only: corrected arms with the predicted z instead of the parent z.

## Endpoints (development instances)
Primary: instance-mean SB regret on Phase A's sampled nodes (depth ≥ 7,
exact product SB on all candidates); recovery = (PC-0 − arm)/(PC-0 − fresh),
ratio of means. Secondary: top-1 agreement with fresh v3 (depth ≥ 7 and all
depths), centred-logit error, head time per node.

**Screen (all must hold to continue to multi-step):**
1. best dyn+G recovers ≥ 50%;
2. dyn+G has lower SB regret than copy+G with the same loss on ≥ 8/10 dev
   instances (engineering screen, not a significance test; effect sizes and
   instance intervals reported);
3. dyn+G beats the cached+LP direct scorer (mean SB regret);
4. head time ≤ 2 ms per node (single process).
If copy+G or the direct scorer reaches ≥ 50% but dyn+G does not beat them,
the gain is attributed to observation/context reuse, not to the dynamics; no
world-model claim. One-step results are diagnostic: deployment needs k ≥ 8
(refresh-4 costs +59 ms/node).
