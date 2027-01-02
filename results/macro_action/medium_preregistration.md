# CPU test 2 — macro-action headroom: pre-registration (2026-12-28, before any run)

Instances: 10 fresh medium dev seeds 750040–750049 (hash-disjoint from all
recorded results; 760000+ untouched). Solver: exact hybrid B&B, no cuts/dives,
node limit 1,000, identical root incumbent. Tool: `tools/macro_action.py`.

Strategies (per-node branching rule): P0 PC-0; P1 v3 depth ≤ 3; P2 v3 depth ≤ 6
(base); P3 v3 at every depth; P4 exact product SB over v3's top-5 at every
depth; P5a/P5b uniform random in v3's top-5 at every depth (perturbation
control, same encoder use as P3).

Runs: fixed P0, P1, P2, P3, P5a for the whole run (fixed P4 dropped for
runtime; P4 tested in windows). Switch runs: base P2 to checkpoint c, strategy S
for nodes c+1..c+H, P2 afterwards; (c, H) ∈ {(0,64), (0,256), (128,128),
(500,256)}; S ∈ {P0, P1, P3, P4, P5a, P5b}. 40 segments (10 × 4).

Recorded per segment: neural decisions, decisions differing from PC-0, depth
distribution, encoder time, speculative LPs/iterations/time, LB, incumbent,
open nodes, ordinary LP iterations, wall time per node.

Work metric per segment: ordinary LP iterations a run needs to reach
T = base's global LB at node c+H, divided by the base's (censored at 1,000
nodes → iterations at the cap, reported as censored).

Primary screen (exploratory engineering gate, all must hold):
1. Structured best-of-3 {P2, P0, P3} (selected per segment by the work ratio)
   has geometric-mean ratio ≤ 0.95, AND is better than the matched
   perturbation best-of-3 {P2, P5a, P5b} (paired Wilcoxon over segments,
   p < 0.05).
2. Persistence: the per-segment winner's LB at 1,000 nodes is not lower than
   base on average.
3. Diversity: at least two strategies each win ≥ 20% of segments.
4. Practicality: the structured best-of-3 also gains at matched wall time
   (LB at base's wall time for node c+H, including encoder and probe time).
Secondary: best-of-all switching strategies; matched-iteration and matched-
wall-time LB; globally best fixed vs instance-best fixed vs segment-best
(single switch from base); per-window breakdown; same-strategy behavioural
distinctness (decisions ≠ PC-0) per window.

Limitations declared in advance: single switches from the base trajectory
(not sequential multi-switch trajectories — those follow only if the single-
switch oracle passes); 10 instances; selection and evaluation on the same
segment for the oracle (it is a ceiling, not a deployable policy).
