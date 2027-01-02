# Path E — Chvátal–Gomory separation headroom (pre-registration; committed before execution)

1 January 2027. User-approved. Path B is on hold, and the DP solver
confirmation is kept as a separate opportunity. No training and no
production solver changes. Script: `tools/cg_headroom.py`.

## Question

How much of the root integrality gap can CG cuts with general
(non-uniform) multipliers close on our medium and hard Set Cover
instances? And is the answer limited by the cut family or by the
separator?

## Setup

- **Instances:** medium and hard seeds 1600–1604 (the development
  instances of `intervention-design.md`).
- **Reference:**
  - L₀: the corrected root LP (HiGHS, presolve off).
  - U: SCIP's incumbent (single thread, 120 s medium / 300 s hard),
    computed as in `tools/cut_opportunity.scip_reference`.
  - Gap closed = 100 (LB − L₀)/(U − L₀). U is usually not proven optimal,
    so this *understates* the true share closed.
- **Separator (Fischetti–Lodi CG-MIP, covering form).** Rows:
  - Ax ≥ 1 with multipliers u_i ∈ [0, 1);
  - the upper bounds −x_j ≥ −1 with multipliers v_j ∈ [0, 1) on support
    columns (x*_j > 0).
  - Integer α_j ≥ Σ_i u_i A_ij − v_j for j in the support. Off-support
    columns take α_j = ⌈uA_j⌉ afterwards.
  - Integer β ≤ ub − Σ v + 1 − 10⁻⁴.
  - Objective: maximise the violation β − Σ_j α_j x*_j.
  - Solved with SCIP, 1 thread.
  - Validity needs no trust in the MIP: every cut is rebuilt in **exact
    integer arithmetic** from multipliers rounded to rationals (the
    denominator k, or 1,000 for the continuous formulation), as
    ⌈uA − v⌉x ≥ ⌈ub − Σv⌉, which is valid for any u, v ≥ 0.
  - Checked against the SCIP incumbent and by a brute-force unit test
    (`tests/test_cg_cuts.py`).
- **Formulations:** multipliers restricted to {0, 1/k, …, (k−1)/k} for
  k = 2, 3, 4, 5, plus continuous u, v ∈ [0, 0.999].
- **Rounds and cuts:**
  - up to 5 rounds;
  - up to 10 cuts per round from the SCIP solution pool: violation ≥ 0.01,
    ordered by efficacy, pairwise cosine < 0.9;
  - stop early if no cut reaches violation 0.01.
- **Budget:** 30 s per separation MIP (per round, per formulation). Cap:
  5 formulations × 5 rounds × 30 s plus the higher-rank track, about
  15 min per instance.
- **Rank tracks:**
  - **rank-1:** each round separates over the original rows and bounds
    only (with the current x*);
  - **higher-rank:** continuous formulation only; rows also include the
    cuts added so far.
  - Reported separately.
- **Recorded per round:**
  - LB and gap closed;
  - best violation found and the separation MIP's **dual bound**
    (certified maximum violation), i.e. the separation optimality gap;
  - cuts added, density (nonzeros) and maximum pairwise cosine;
  - LP re-solve time and iterations.
- **Controls:**
  - no cuts (0);
  - the existing zero-half heuristic (`bnb_wm/solver/zerohalf.py`), 5 rounds
    × 10 cuts;
  - continued branching: the 4-expansion best-first lift from
    `results/interventions/frontier.jsonl`, converted to gap %.
- **Execution:** the 10 instances run in 4 parallel workers. Separation
  budgets are wall-clock limits and this is not a solver timing claim.
  Timings are reported as indicative.

## Pre-registered decision (user's table; uses the best rank-1 formulation, mean over the 10 instances, medium and hard also reported separately)

| Result | Decision |
|---|---|
| < 2% gap closed, with strong separation certificates (dual bound < 0.01 violation in the final round for most instances) | deprioritise the tested CG family |
| < 2%, separation unresolved (dual bound ≥ 0.01 with no cut found) | inconclusive |
| 2–5% | investigate whether separation can be accelerated enough |
| 5–10% | strong candidate for learned generation |
| > 10% | prioritise Path E implementation |
| strong closure but excessive downstream LP cost | investigate sparse generation and selective deployment |

Practical value is ultimately decided by equal-wall-time performance
against continued A-3 search. This test only establishes headroom.

## Amendment 1 (before the full run; from 2 debugging smoke runs on medium 1600/1601)

- **Finding:** unseeded, SCIP's CG-MIP found **no** violated cut in 30 s,
  and its dual bound stayed trivial ((k−1)/k; about 1 for continuous).
- **But a violated CG cut exists:** the heuristic zero-half cut (a k = 2 CG
  cut) has violation 0.102 and is exactly representable (w = its rows,
  v = 0).
- **Change:** each separation MIP now:
  - (a) uses aggressive SCIP primal heuristics;
  - (b) is seeded with the heuristic zero-half cuts (up to 20, as
    u = 1/2 solutions, for even k and continuous);
  - (c) receives those seed cuts directly into its candidate pool.
- The cut family, the validity argument (exact rebuild) and the meaning of
  the dual bound are unchanged.
- Reported per round:
  - `best_seed` (the heuristic) vs `best_mip` (the MIP's own solutions);
  - the number of seed and MIP cuts.

  This shows whether the exact separator adds anything beyond the
  heuristic.
- **Consequence for the decision table:** the dual bounds are likely to
  stay weak, i.e. "separation unresolved". The table is applied as
  pre-registered.

## Result (2027-01-01)

Data: `results/interventions/cg_headroom.jsonl` and
`cg_headroom_report.txt` (`tools/cg_headroom_report.py`). 10/10 instances.
The gap denominator uses SCIP incumbents (none proven optimal), so shares
are understated, equally for every arm.

**Gap closed after ≤ 5 rounds:**

| Track | Medium | Hard |
|---|---|---|
| rank-1, k = 2 | 0.411% | 0.000% |
| rank-1, k = 3 | 0.042% | 0.000% |
| rank-1, k = 4 | 0.431% | 0.000% |
| rank-1, k = 5 | 0.000% | 0.000% |
| **rank-1, continuous (best)** | **0.450%** | **0.000%** |
| higher-rank, continuous | 0.439% | 0.000% |
| zero-half heuristic (control) | 0.446% | 0.000% |
| **4 branching expansions (control)** | **6.07%** | **3.09%** |

**Separation quality:**
- The MIP's own cuts beat the heuristic seeds in violation on medium
  (continuous: 0.227 vs 0.140). k = 3 finds only rare small cuts; k = 5
  finds none.
- Despite that, the gap closed is **no better than zero-half alone**.
- Hard: the best violation anywhere is 0.004. There are essentially no
  violated CG cuts at the hard roots.

**Certificates:**
- Every separation MIP hit its 30 s limit with a trivial dual bound:
  (k−1)/k, and about 1 for continuous.
- No round is certified as cut-free.
- Cuts are dense (130–300 nonzeros). LP re-solves: about 8 ms medium and
  about 35 ms hard.

**Pre-registered decision:** < 2% closure with separation **unresolved** →
**INCONCLUSIVE**.
- Strong certificates are not obtainable for this MIP at this budget. The
  dual bounds stay at their trivial values.
- The achieved evidence is one-sided:
  - even the MIP's more violated cuts leave medium at the zero-half level
    (about 0.45%) and hard at 0%;
  - four branching expansions close 13× (medium) and > 300× (hard) more
    of the gap.
