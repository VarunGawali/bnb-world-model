# Stage 1 — exact SB reranking of A-3's shortlist (pre-registration)

Written 2026-12-30, before any Stage 1 data. Approved by the user on the same day.

## Question

Does choosing among A-3's top-k candidates with exact one-step lookahead
(product strong branching) improve bound progression over A-3, and over a
random choice within the same top-k? This tests whether there is decision
headroom for a world model that predicts the consequences of candidate
branchings. It is a headroom test, not a time-competitive method: the probe
LPs cost far more than the 1–3 ms per node budget.

## Setup

- Instances: medium (500×1000), seeds **750460–750463**. A search of the
  repository found no earlier use of these seeds.
- Solver: exact best-bound B&B over HiGHS, parent basis (`BNB_BASIS_MODE=parent`),
  no cuts, no diving, default primal heuristic. A-3 means v3 at depth ≤ 3 and
  the fixed-anchor direct scorer below.
- Intervention: at every branching node with depth > 3 and ≥ 2 fractional
  candidates, after A-3 scores the candidates.
- Arms (`tools/revalidate_controlled.py`):

  | Arm | Choice at deep nodes |
  |---|---|
  | `A3` | A-3's top-1 |
  | `A3r3` | uniform at random within A-3's top-3 (perturbation control) |
  | `A3r5` | uniform at random within A-3's top-5 (perturbation control) |
  | `A3sb3` | exact product SB over A-3's top-3 (ties go to A-3's rank) |
  | `A3sb5` | exact product SB over A-3's top-5 (ties go to A-3's rank) |

- Probe LPs are solved on a separate HiGHS instance, warm from the node's
  optimal basis. They never change incumbents, pseudocosts or the main LP.
  They are counted separately (`spec_lp`, `spec_iters`, `spec_time`).
- Limits: 2,000 nodes, no time limit.
- Controls: one process at a time, one thread for every library, arm order
  shuffled per instance, identical warm-up.
- Normalisation reference: one `A3dive` run per instance (300 s, same protocol
  as the medium diving experiment). It is used only for U*.

## Measures

- % initial gap closed = 100·(LB − L0)/(U* − L0). L0 is the root LP;
  U* is the best incumbent over all six runs on the instance.
- With best-bound search, the lower bound at a given node count does not
  depend on the incumbent, so the different incumbents across arms do not
  bias the comparison.
- Measured at 250, 500, 1,000 and 2,000 nodes:
  - LB (% gap closed);
  - ordinary LP solves and iterations;
  - speculative LP solves, iterations and time;
  - wall time.
- **Matched ordinary LP work:** W is A-3's cumulative ordinary LP iterations
  at 1,000 nodes. Each arm is compared at its last node with cumulative
  ordinary iterations ≤ W.

## Gate (per SB arm; all four must hold)

1. Mean Δ LB vs A-3 at 1,000 nodes ≥ **+0.5 pts**.
2. Δ > 0 on **≥ 3/4** instances at 1,000 nodes.
3. Mean Δ vs A-3 at matched ordinary LP work > 0, positive on ≥ 3/4 instances.
4. Mean Δ vs the random control with the same k at 1,000 nodes > 0, positive
   on ≥ 3/4 instances.

This is a screen: with n = 4 no significance claim is possible. Any claim
needs independent confirmation on fresh instances.

## Interpretation (fixed in advance)

| Outcome | Next direction |
|---|---|
| SB3 and SB5 pass | analytical simplex estimate + learned residual dynamics |
| Only SB5 passes | batched counterfactual prediction over five candidates |
| SB ahead at 250/500 but not at 1,000/2,000 | horizon-dependent planning |
| Neither passes, SB ≥ A-3 | generalized (two-variable) branching |
| SB below A-3 at 1,000 nodes | reconsider the planning objective and action space |

Wall time is reported but is not part of the gate.

## Commands

```bash
export PYTHONPATH=. BNB_BASIS_MODE=parent
python tools/revalidate_controlled.py --arms A3 A3r3 A3r5 A3sb3 A3sb5 \
    --seeds 750460 750461 750462 750463 --node_limit 2000 --time_limit 100000 \
    --out results/latent_corr/stage1_medium.jsonl
python tools/revalidate_controlled.py --arms A3dive \
    --seeds 750460 750461 750462 750463 --out results/latent_corr/stage1_medium_ref.jsonl
python tools/stage1_analyze.py results/latent_corr/stage1_medium.jsonl \
    --ref results/latent_corr/stage1_medium_ref.jsonl
```
