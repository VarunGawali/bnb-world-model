# Stage 2C — does planning beat better aggregation of immediate gains? (pre-registration)

Written 2026-12-30, before any data on the instances below. Approved by the user
on the same day (scope: A-3, SB3, SUM3, OFFSET3, ADD3, EXACT2).

## Background (exploratory, from the committed Stage 2 data)

- Codex's post-hoc analysis was reproduced exactly by
  `tools/stage2_scoring_controls.py` on `stage2_medium.jsonl`. Two-step regret
  (primary oracle / supplementary oracle):

  | Rule | Primary | Supplementary |
  |---|---|---|
  | SB3 (g0·g1) | 0.1517 | 0.0770 |
  | SUM3 (g0+g1) | 0.0639 | 0.0199 |
  | OFFSET3 | 0.0662 | 0.0189 |
  | ADD3 (additive planner) | 0.0782 | 0.0336 |
  | EXACT2 (X_B, inherited + exact) | 0.0600 | 0.0299 |

  - SUM3 beats ADD3 on 4/4 instances (primary) and 3/4 (supplementary).
  - Interaction contrast (A−B)−(C−D) = −0.00859 (−5.7% of SB3's regret); signs
    − − + + across instances.
- These are hypothesis-generating only (n = 4, post hoc). Stage 2C asks
  whether any of this becomes faster bound progress inside the solver.

## Question

Does two-step planning improve proof progress beyond changing how the two
immediate directional gains are aggregated?

## Setup

- Instances: medium (500×1000), seeds **750480–750483**. A search of the
  repository (code, docs, results) found no earlier use.
- Solver and protocol: identical to Stage 1 (`stage1_preregistration.md`):
  - exact best-bound B&B over HiGHS, parent basis, no cuts, no diving, default
    primal heuristic;
  - 2,000 nodes, no time limit;
  - one process at a time, one thread per library, arm order shuffled per
    instance, identical warm-up;
  - A-3 = v3 at depth ≤ 3 + fixed-anchor direct scorer below.
- Intervention: every branching node with depth > 3 and ≥ 2 fractional
  candidates, after A-3 scores the candidates; choice among **A-3's top-3**.
- Probe LPs: separate HiGHS instance, warm from the node's basis. They never
  change incumbents, pseudocosts or the main LP, and are counted separately
  (`spec_lp`, `spec_iters`, `spec_time`).
- Gains, as in Stage 2 (`tools/stage2_screen.py`):
  - g = min(max(child LP − v, 0), cap);
  - an infeasible child gets cap;
  - cap = U − v (10⁶ without an incumbent).
- Ties go to A-3's rank. A candidate with an unresolved probe is dropped; if
  none remain, A-3's choice is kept (counted).

| Arm | Rule at deep nodes | Probe LPs per node |
|---|---|---|
| `A3` | A-3's top-1 | 0 |
| `C2SB3` | g0·g1 (product SB, capped gains) | 6 |
| `C2SUM3` | g0 + g1 | 6 |
| `C2OFF3` | (g0 + m)(g1 + m); m = weaker gain of the C2SB3 winner, common to all three | 6 |
| `C2ADD3` | Π over sides of min(cap, g_a[side] + min g_b); b = product-SB best other top-3 candidate (parent information only) | 6 |
| `C2EX2` | Π over sides of min(cap, gc + min g(b \| child)); b = the inherited top-3 candidate (fractional at the child) with the best exact child product | ≤ 30 |

C2EX2 details:
- A closed child (infeasible, no fractional variable, or LP ≥ U) gets cap.
- Grandchild gains use the Stage 2 definition, relative to the parent value
  and capped.
- Ties between b go to A-3's parent rank. Stage 2 used A-3's rank at the
  child, which would need extra encoder calls.
- If no inherited candidate is fractional at the child (0% of Stage 2
  children), the child's most fractional variable is used and counted
  (`c2_ex2_fallback`).
- C2EX2 and C2ADD3 break score ties by the product score.

Implementation: `tools/latent_prop_solver._stage2c_rerank` (a subclass method;
the core solver is unchanged), arms in `tools/revalidate_controlled.py`.

Normalisation reference: one `A3dive` run per instance (300 s, as in Stage 1),
used only for U*.

## Measures

- % initial gap closed = 100·(LB − L0)/(U* − L0). L0 is the root LP; U* is
  the best incumbent over all runs on the instance.
- Measured at 250, 500, 1,000 and 2,000 nodes:
  - LB;
  - ordinary LP solves and iterations;
  - probe LP solves, iterations and time;
  - wall time.
- Matched ordinary LP work: W = A-3's ordinary iterations at 1,000 nodes; each
  arm is read at its last node with cumulative ordinary iterations ≤ W.
- Wall time is reported but makes no efficiency claim: every arm here is an
  oracle (exact probes).

## Decision rule (primary: LB at 1,000 nodes)

1. Strongest immediate-gain control: the arm among C2SB3, C2SUM3 and C2OFF3
   with the highest mean LB at 1,000 nodes.
2. A planner (C2ADD3, C2EX2) passes if all three hold against that control:
   - mean Δ ≥ **+0.25 pts**;
   - Δ > 0 on ≥ 3/4 instances;
   - at matched ordinary LP work, mean Δ > 0 and Δ > 0 on ≥ 3/4.
3. An aggregation control (C2SUM3, C2OFF3) "wins" if it passes the same
   three tests against C2SB3.
4. Outcome:
   - if any planner passes, the passing planner with the higher mean wins;
   - else, if any aggregation control passes, the passing control with the
     higher mean wins;
   - else SB3 remains strongest.

| Outcome | Research direction |
|---|---|
| SUM3 wins | learn directional LP responses; investigate broader planning queries |
| OFFSET3 wins | investigate state-dependent aggregation of predicted responses |
| ADD3 wins | learn directional gains with an additive planning controller |
| EXACT2 wins | prioritise learned interaction dynamics and reusable successor states |
| SB3 remains strongest | efficient one-step counterfactual prediction and alternative planning objectives |

This is a development screen (n = 4). Any claim needs independent
confirmation on fresh instances.

## Smoke test (before data; not evidence)

- 300 nodes on Stage 1 seed 750460 (already used), all arms plus Stage 1's
  `A3sb3`, written to the scratchpad only.
- C2SB3 reproduced A3sb3 exactly (same LB 49.646, same incumbent).
- Probe counts as designed: 6.0 per node for the one-step arms, 29.9 for
  C2EX2. No unresolved probes; the analyser runs end to end.
- C2EX2 costs about 0.5 s per node, so about 17 min per instance at 2,000
  nodes. The whole run is about 2.5–3 h.

## Commands

```
export PYTHONPATH=. BNB_BASIS_MODE=parent
python tools/revalidate_controlled.py --tier medium --arms A3 C2SB3 C2SUM3 C2OFF3 C2ADD3 C2EX2 \
    --seeds 750480 750481 750482 750483 --node_limit 2000 --time_limit 1000000 \
    --out results/latent_corr/stage2c_medium.jsonl
python tools/revalidate_controlled.py --tier medium --arms A3dive \
    --seeds 750480 750481 750482 750483 --time_limit 300 \
    --out results/latent_corr/stage2c_medium_ref.jsonl
python tools/stage2c_analyze.py results/latent_corr/stage2c_medium.jsonl \
    --ref results/latent_corr/stage2c_medium_ref.jsonl
```

No training, no architecture changes, no report or slide changes.

## Result (2026-12-30; `stage2c_medium{,_ref}.jsonl`, `stage2c_medium_analysis.txt`)

- Controls clean: hashes match, no thread violations, parent basis, root LP
  identical, certification ok, 0 unresolved probes, 2 C2EX2 fallbacks (one
  instance).
- Outcome: **SB3 remains strongest**. No planner and no aggregation control passes.

  | Δ LB vs C2SB3 @ 1,000 nodes | mean | instances > 0 | matched LP work |
  |---|---|---|---|
  | C2OFF3 | −0.47 | 0/4 | −0.51 (0/4) |
  | C2SUM3 | −0.80 | 0/4 | −0.84 (0/4) |
  | C2EX2 | −0.99 | 0/4 | −0.98 (0/4) |
  | C2ADD3 | −1.00 | 0/4 | −1.04 (0/4) |

- Same ordering at 250, 500 and 2,000 nodes (all 0/4 vs SB3, except OFF3 1/4
  at 500).
- SB3 vs A-3: +0.71 / +0.64 / +0.68 / +0.77 at 250 / 500 / 1,000 / 2,000
  nodes (4/4 each); +0.63 at matched ordinary LP work (4/4). This replicates
  Stage 1 (+0.73 at 1,000 nodes) on fresh instances.
- SUM3, ADD3 and EX2 are below A-3 itself at 1,000 nodes. OFF3 is between
  A-3 and SB3.
- Reading: the Stage 2 two-step regret objective does not predict solver
  progress here. The rules it favoured (SUM, ADD, EX2) are the worst in the
  solver, and the product rule it penalised is the best.
