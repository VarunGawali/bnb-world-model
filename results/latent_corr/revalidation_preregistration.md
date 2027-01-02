# Pre-registration — controlled revalidation vs PC-0 and SCIP (P2/P3)

Written 2026-12-29, before any run on the instances below.

## Why
All earlier hybrid-vs-PC-0 and hybrid-vs-SCIP timings ran with uncontrolled
BLAS/OpenMP threads (see `thread_audit.md`). Stage 2 confirmed A-3 over hyb-6
(10/10, p = 0.002). This test re-checks the deployed hybrid and A-3 against
PC-0 and SCIP under the controlled protocol.

## Runner
`tools/revalidate_controlled.py`. It uses the same harness as Stage 2.
- Arms:
  - **pc0**: PC-0 at every depth. This is the hybrid's own PC-0 fallback with
    neural depth −1, so there are no encoder calls.
  - **hyb6**: the deployed hybrid.
  - **A3**: v3 at depth ≤ 3, fixed-anchor scorer below.
  - **scip**: SCIP 10 default, with presolve, cuts and heuristics.
- Controls:
  - One process at a time, each run in a fresh spawn process.
  - BLAS/OpenMP/torch/HiGHS at 1 thread, and SCIP at 1 thread.
  - Arm order shuffled per instance.
  - Identical warm-up per arm.
  - 300 s limit and a 50,000-node cap.
  - Thread state and load are recorded with every run.
- Instances: medium, **750084–750093**, index 0. These seeds are fresh and
  untouched. 760000+ stays reserved.

## Endpoints
- Normalisation, per instance, identical for all arms:
  - L0 = our root LP bound.
  - U* = best incumbent found by any arm by 300 s.
  - Gap closed = 100·(LB − L0)/(U* − L0).
  - SCIP's own presolved bound uses the same L0 and U*.
- **Primary:** LB @ 120 s and LB @ 300 s, as % gap closed.
- Secondary:
  - proven gap (UB − LB)/UB at 300 s;
  - primal gap (UB − U*)/U* at 120 s and 300 s;
  - primal integral over [0, 300 s];
  - nodes;
  - LP iterations;
  - LB at 1,000 nodes (B&B arms only).
- Certification: LB ≤ incumbent for every run, and no thread violations.

## Claims (fixed now)
Paired Wilcoxon over 10 instances, Holm-adjusted over the four primary
comparisons at 300 s. The 120 s results are reported alongside.
1. **A3 − pc0** LB: mean > 0, ≥ 7/10, Holm p < 0.05.
2. **hyb6 − pc0** LB: same rule. This revalidates the historical claim.
3. **A3 − scip** LB: same rule.
4. **hyb6 − scip** LB: same rule.

Primal and primal-integral comparisons with SCIP are secondary. No claim is
made unless p < 0.05 after Holm over those secondary comparisons. Historically,
SCIP was stronger on primal gap without dives, and the dive rows are not part
of this test.

## Not in scope
- Periodic diving and the hard tier. These follow only if A3 holds up here, as
  the user decided.
- No training and no architecture changes. Report and slides unchanged.

## Rerun under the corrected warm start (added 2026-12-29, before any rerun data)
- Same instances (750084–750093), arms pc0, hyb6, A3, 300 s, 50,000-node cap,
  same endpoints and the same 4 Holm-corrected primary claims.
- Parent basis installed (`BNB_BASIS_MODE=parent`, recorded per row as
  `basis_mode`). Output: `revalidation_medium_parent.jsonl`.
- SCIP does not use `LPBackend`, so its 10 runs from the legacy-basis file are
  reused. They ran in the same container with the same thread settings, on
  the same instances (hashes are checked at merge) and with the same clock
  convention.
- The legacy-basis results stay in `revalidation_medium.jsonl`, labelled legacy.
- Reported alongside: legacy → parent change per arm (LB @ 300 s, nodes, LP time).
