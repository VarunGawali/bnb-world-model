# CPU test 6, Stage 2: solver-level anchor-depth ablation. Pre-registration

Written 2026-12-29, before any Stage 2 run.

## Question
- How few fresh graph encodings keep branching competitive at equal wall time?
- Does a learned state transition add anything beyond cheap
  observation-conditioned updates, at any anchor depth?

## Configurations
Tool: `tools/latent_anchor_solver.py`. 17 configurations per instance.
- d ∈ {0, 3, 6}, each with:
  - `hyb-d`: v3 on fresh encodings at depth ≤ d, PC-0 below.
  - `A-d`: fixed-anchor direct scorer.
  - `B-d`: copy + G.
  - `C-d`: pretrained dynamics + G.
  - `D-d`: new transition + G.
- `R-d` (random-init dynamics + G) at d ∈ {0, 3} only.
- `hyb-6` is the current deployment and the common reference at every d.
- Heads: Stage B, seed 0, as fitted. No retraining, no architecture changes.
- B, C, D and R propagate incrementally with a full-precision (fp32) cache.
  This is numerically identical to replay: verified at d = 0, 3 and 6, with
  max logit difference 0.0 and choice agreement 1.0.

## Protocol
- Controlled, as in test 5b:
  - one process at a time, a fresh process per run;
  - every numerical library and HiGHS at 1 thread (recorded per run);
  - configuration order shuffled per instance with `random.Random(seed)`;
  - identical 10-node warm-up;
  - 180 s limit, 20,000-node cap;
  - best-bound search, no cuts, no dives.
- **Pilot (exploratory, configuration selection): medium 750071–750073.**
- **Confirmation set, reserved, untouched until selection is fixed:
  medium 750074–750083.** Reserved 760000+ stays untouched.

## Endpoints, all reported against hyb-6
- **Primary:** LB @ 120 s, as % of the initial gap.
- **Secondary:**
  - LB @ 60 s and 180 s;
  - LB–time AUC over [0, 120 s];
  - LB at 500, 1,000 and 2,000 nodes;
  - LB at hyb-6's LP iterations at 1,000 nodes;
  - nodes in 120 s;
  - encoder calls and encoder time;
  - full profile (as in 5b);
  - effective extra ms per deep node (time to 2,000 nodes vs hyb-6);
  - peak cache memory and peak RSS.
- **Shallow decision quality (offline, dev trajectories 750051–750060):**
  - exact product SB at every node of depth 1–6
    (`tools/latent_anchor_shallow_sb.py`);
  - per arm and d: SB regret and recovery at depth 1–6 (where d < 6 makes
    them cached decisions);
  - the hyb-d fallback's PC-0 regret at the same nodes.

## Pilot selection rule (fixed now)
- **Practical configuration:** the configuration with the highest mean LB @
  120 s over the pilot, among those with mean > hyb-6. If none beats hyb-6,
  the best one is still confirmed and reported as such.
- **Attribution:** at the d where C does best on the pilot, C-d vs B-d, D-d
  and R-d (and A-d).
- The pilot itself makes no claims (n = 3).

## Confirmation (750074–750083; runs only the selected configurations)
- Runs: hyb-6, the selected practical configuration, and B, C, D and R at
  the attribution d (R only if that d ∈ {0, 3}).
- **Practical claim:** selected − hyb-6 at 120 s, mean > 0, ≥ 7/10,
  Wilcoxon p < 0.05.
- **World-model claim:** C − B, C − D and C − R at 120 s each mean > 0 and
  ≥ 8/10. It also needs C ≥ B at matched nodes (mean). Otherwise attribution
  stays unestablished.
