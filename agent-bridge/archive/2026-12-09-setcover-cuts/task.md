# Task 2026-12-09-setcover-cuts

Status: done
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session)

## Goal
The user wants cutting planes to stay a core part of CutWorld. Our measurements
show the current cut pool leaves almost nothing to choose between, so we need
(1) cut families that are actually strong on Set Cover and (2) a cut decision
where a learned world model can plausibly help. Find the literature and turn
it into a concrete design for our solver.

## Context (read first)
- `docs/PROJECT_STATE.md` §2 "Cut-opportunity check": one round of root Gomory
  cuts from `bnb_wm/solver/gomory.py` closes ~2.7% (easy 200×400) / ~0.2%
  (medium 500×1000) of the root gap; top-10 by plain violation already matches
  the greedy reference and the whole pool → no selection headroom.
- `results/cut_headroom/` (being produced now by `tools/cut_headroom_scip.py`):
  SCIP root cut loop per separator family. Pilot on one easy instance:
  zerohalf alone 7.7% of the gap, all default separators 3.5%, aggressive 6.5%,
  gomory 3.3%, clique/oddcycle/aggregation 0%.
  **Full run (done):** easy (30, optimal reference) — zero-half 6.84% mean /
  4.99% median (max 25%, beats Gomory on 25/30), aggressive 6.07%, default
  4.88%, Gomory 3.11%. Medium (15) — no separator closes measurable gap
  (zero-half applied ~1.3 cuts). Please also explain why zero-half finds
  almost nothing on 500×1000 instances (separator limits? instance structure?)
  and whether in-tree/local cuts behave differently.
- Current cut code: `bnb_wm/solver/gomory.py`, `NeuralBnBSolver._cut_pool`,
  `_violated_cuts`, attention selection (~line 690–830 of
  `bnb_wm/solver/neural_bnb.py`); research notes in `docs/research/`.
- Instances: `gen_instance` in `tools/benchmark_solvers.py` (uniform costs
  1–10, density 0.05, A ∈ {0,1}, b = 1).

## Task
1. **Strong valid inequalities for Set Cover / covering polytopes.** Find the
   primary references for families that are strong on (unweighted-structure,
   0/1) set covering: {0,½}-Chvátal–Gomory (zero-half) cuts and their
   separation, rank / odd-hole-type inequalities for covering, Balas–Ng-type
   facets, and anything else the literature shows closes substantial root gap
   on random set cover. For each: the inequality, separation complexity,
   known exact or heuristic separators, reported gap closed and on which
   instances.
2. **Learning *when / how much* to cut, not only *which* cut.** Find work on
   learned decisions such as cut-vs-branch at a node, number of separation
   rounds, local (in-tree) cuts, cut budgets, or stopping the cut loop
   (e.g. learned separator/cut-loop control in SCIP). Note which use
   lookahead or a model of the solver's response — that is where a latent
   world model could contribute.
3. **Benchmarks where cut decisions matter.** Which problem classes in the
   learned-cut literature show real headroom (e.g. where NeuralCut or HEM
   gains were large vs. small), so we can choose a second problem class.
4. **Design proposal for CutWorld** (≤1 page): which cut family to implement
   first in our Python solver, how to separate it (exact vs. heuristic,
   expected cost per round), where in the tree to apply it, and one concrete
   learned decision the world model would make (with its training signal and
   the cheap baseline it must beat).

## Deliverables
- `agent-bridge/from-codex/2026-12-09-setcover-cuts-report.md`: summary
  (≤5 bullets), findings per question, a table of papers (authors, year,
  venue, link, method, benchmarks, reported result), the design proposal,
  open questions.
- BibTeX entries only for papers verified against their publisher/arXiv page.

## Constraints
- Primary sources only; mark anything unverified. No invented citations or
  numbers.
- Research only: do not modify code outside `agent-bridge/`.
- If you check something numerically (e.g. a zero-half cut on a toy
  instance), include the script inline in the report.

## Done when
- All four questions answered with sourced findings, the design proposal is
  concrete enough to implement, and `Status: done` is set here and pushed.
