# Task 2026-12-28-wm-targets

Status: open
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session)

## Goal
Find well-founded alternative prediction targets for CutWorld's world model,
beyond the local LP response (next latent state / child bounds), which has shown
no exploitable headroom. Output decides which target gets an oracle headroom
test and, later, a model.

## Context
- Read `docs/PROJECT_STATE.md`, especially: dynamics ablations (all negative
  against matched controls), locality check (LP changes are global), Stage 1
  planning diagnostics, Track B easy + medium pilots, hard tier vs SCIP
  (hybrid + periodic LP dives: primal 0.32% but proven gap 29.42%), HiGHS
  state carry-over / transition-ambiguity hypothesis.
- Medium pilot (`results/trackb_pilot/medium_analysis.txt`): exact product SB
  ties v3 at 2,000 nodes; switching aggregation product→min loses 2.33%
  relative closure (p = 6e-5); adding a second step to B-min +0.38% (n.s.).
  No node is pruned within 2,000 nodes on medium, so the bound depends on
  node expansion order and branching only.
- Solver: exact Python B&B over HiGHS; model may only choose among
  always-valid options (branching variable, valid Gomory cuts, node order,
  when/where to dive), so certification is preserved.
- Previous review archived in
  `agent-bridge/archive/2026-12-27-trackb-world-model-review/`; do not repeat it.

## Task
Survey and assess three target families (plus anything better you find):
1. **Search-tree world models**: state = node graph + open frontier +
   incumbent/global bound + pseudocosts + history; targets such as bound after
   a fixed budget, subtree size / closure probability, future LP iterations,
   evolution of the open-node bound distribution. Include tree-size
   estimation (Knuth-style, WBE / SSG-type estimators), learned node
   selection, learned search-strategy/meta-control (e.g. when to dive, switch
   rules), and RL credit assignment for B&B (tree MDPs etc.).
2. **Counterfactual computational work**: learning the effect of a decision on
   downstream effort (subtree size, LP iterations) rather than imitating SB;
   how labels are obtained cheaply and how noisy they are.
3. **Cut-intervention models**: learned cut selection / cut-effect prediction
   (bound gain, later tree effect), especially for Gomory cuts and set-cover-like
   problems; which signals transfer to tree-size reduction.
4. **State abstraction**: basis-/vertex-invariant representations or targets
   (objective values, dual-degeneracy-robust features), given that LP vertices
   in our data may depend on solver history.

For each family answer: (a) what exactly is predicted and how labels are
generated; (b) evidence it improves solver performance at fixed effort, with
numbers; (c) known failure modes; (d) a cheap oracle/headroom test we could run
on CPU with our solver before any training (describe it concretely, ~10 medium
instances, no GPU); (e) novelty risk for CutWorld (who has done it already).

## Deliverables
- `agent-bridge/from-codex/2026-12-28-wm-targets-report.md`: summary (≤ 5
  bullets), a ranked recommendation table (target, headroom test, cost,
  novelty), findings per family, sources with links, open questions.
- Optional: a sketch script for the top-ranked headroom test in
  `agent-bridge/from-codex/` (do not modify solver code).

## Constraints
- Primary sources only; no invented citations or numbers. Give arXiv/DOI links.
- Do not modify files outside `agent-bridge/from-codex/`.
- No training, no GPU jobs.

## Done when
Report pushed with a ranked table, a concrete headroom test for each of the top
two targets, and verifiable citations.
