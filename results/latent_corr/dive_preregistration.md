# A-3 + periodic LP diving — preregistration (DRAFT, not launched)

Status: prepared 2026-12-29; waiting for review after the near-tie screen.
Corrected warm start (`BNB_BASIS_MODE=parent`). Nothing is trained.

## Question

A-3 closes much more of the dual gap than SCIP (+22.3 pts at 300 s), but its
primal gap is worse (2.12% vs 0.12%). Does periodic LP diving fix the primal
side without giving up the dual-bound lead?

## Arms (`tools/revalidate_controlled.py`)

| arm | branching | diving |
|---|---|---|
| `A3` | A-3 (anchor 3) | none (in-batch control) |
| `A3dive` | A-3 | root LP4 + 1 randomised LP dive every 200 nodes, capped at 10% of elapsed time |
| `pc0dive` | PC-0 | same diving (shows how much of the effect is the dive vs the branching) |
| `scip` | SCIP default, 1 thread | reused from `revalidation_medium.jsonl` if instance hashes match |

The dive settings are the ones from the 2026-12-25 periodic-dive study. They
are fixed, not tuned here. Every dive cover is checked independently before it
can become the incumbent.

## Stage 1 — medium

- Instances: medium 750084–750093 (same as the revalidation, so SCIP and the
  no-dive rows can be reused), 300 s.
- Same controls as before: one timed process, 1 thread, `runtime_info()`
  recorded, arm order shuffled per seed, warm-up solve discarded.
- 30 runs ≈ 2.6 h.

Primary claims (paired Wilcoxon, Holm over 3):
1. A3dive primal gap @ 300 s < A3.
2. A3dive primal integral [0, 300 s] < SCIP.
3. A3dive LB @ 300 s (% gap closed) > SCIP.

Secondary (reported, not claimed):
- A3dive vs SCIP primal gap @ 300 s.
- A3dive vs A3 LB cost of the dive time.
- A3dive vs pc0dive on LB, proven gap and primal.
- Dive count, hits, dive-time share, rejected covers.

Normalisation: L0 = root LP; U* = best incumbent over all arms in the merged
file. The primal gap is measured against U*.

## Stage 2 — hard (only if Stage 1 claim 1 or 2 passes)

- Arms: A3dive, A3, SCIP.
- Hard instances: 10 fresh seeds (proposed 750300–750309; not used before),
  600 s each, same controls.
- 30 runs ≈ 5 h.
- Same three claims at 600 s, plus LB @ 600 s A3 > SCIP.

## Not in scope

No retraining, no learned dive (it tied LP diving inside the solver), and no
report or slide changes.

## Approved and launched (2026-12-29), additions before any data
- Launched as above: arms A3, A3dive, pc0dive; SCIP reused. Output
  `dive_medium.jsonl`; analysis `tools/dive_analyze.py` (written and
  dry-run on relabelled revalidation rows before the data came in).
- Pass rule (same as the revalidation): right direction, ≥ 7/10 instances,
  Holm-adjusted p < 0.05.
- Primal gap without an incumbent counts as 100%.
- Additional reporting (not claims):
  - dual-bound trade-off A3dive − A3 at 60/120/300 s;
  - actual root and node dive time and dive counts;
  - incumbent-improving dives;
  - primal-gap progression at 5–300 s;
  - covers rejected by the independent check.
- Functional check before launch: 30 s on warm-up instance 750050 (not an
  experiment instance), both dive arms ran, 0 covers rejected.
