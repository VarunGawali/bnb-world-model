# Proposal: anchor-depth ablation (CPU test 6). NOT LAUNCHED.

Question: how few genuine graph encodings keep branching quality competitive,
and does pretrained dynamics beat matched no-dynamics controls when the anchor
is far from the node it scores?

## Arms (per anchor depth d ∈ {0, 2, 3, 4, 6})
- `hyb-d`: v3 on fresh encodings at depth ≤ d, PC-0 below. This is the matched
  baseline at each d; `hyb-6` is the current deployment.
- `A-d`: fixed-anchor direct scorer.
- `B-d`: recursive copy + correction.
- `C-d`: pretrained dynamics + correction.
- `D-d`: new transition + correction.
- `R-d` (only at d ∈ {0, 3}): frozen random-init dynamics + correction.

At most 2^(d+1) − 1 encoder calls: 1, 7, 15, 31, 127.

## Stage 0 — offline, no training (dev trajectories 750051–750060)
- Score every node of depth > d from its depth-d ancestor with the existing
  Stage B heads.
- Metrics:
  - recovery;
  - teacher top-1 agreement;
  - centred logit error;
  - all of the above versus the distance to the anchor.
- Purpose: Stage B heads were trained on rollouts of ≤ 8 steps. Below d = 3,
  most nodes sit more than 8 steps from the anchor. The horizon diagnostic
  already shows agreement near 0.5 at 16 steps for every arm.

## Stage 1 — only if Stage 0 shows long-horizon decay (needs your approval)
- Refit the CPU heads with the curriculum extended to 16 and 32 steps and
  anchors sampled at each d.
- Same seeds, λ selection and controls as Stage B, so B, C, D and R stay matched.

## Stage 2 — solver test, controlled protocol (as in test 5b)
- Sequential runs; all libraries at 1 thread; randomised arm order; same warm-up.
- 180 s limit with a 20,000-node cap. Fresh untouched instances
  (750071–750080). Reserved 760000+ stays untouched.
- Size: 5 d × 5 arms + 2 R arms = 27 runs/instance, about 1.4 h/instance.
  - Phase 2a: d ∈ {0, 3, 6} on 3 instances (about 2.6 h).
  - Phase 2b: all d on 10 instances (about 14 h, can be split across sessions).
- Pre-registered endpoints:
  - Primary: LB @ 120 s versus `hyb-6`.
  - Per d: C-d versus B-d, D-d and A-d (attribution); A-d versus hyb-d.
  - Secondary:
    - LB at 500/1000/2000 nodes;
    - LB at matched LP iterations;
    - AUC;
    - encoder calls and time;
    - per-component profile.
- Hypothesis for the world model: C − B grows as d gets smaller. Support needs
  C > B and C > D on ≥ 8/10 instances at some d ≤ 3, with C ≥ R.

## Risks
- Shallow anchors give poor h for deep nodes, so all cached arms may fall to
  PC-0 quality. That is still a useful negative result.
- With d = 0, z is never refreshed. The policy then depends only on corrected
  h rows, so C's z-path could matter more there: a fair test of the hypothesis.
