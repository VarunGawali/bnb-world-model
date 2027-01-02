# E3 (in-solver cut headroom) and B + D (historical-basis retrieval) — pre-registration

1 January 2027. User-approved. Committed before execution. No training and
no production architecture changes. Timed runs go one process at a time:
E3 first, then B + D.

## E3 — root parity cuts inside A-3 + diving

- **Instances:** development seeds 1600–1604, medium and hard.
- **Solver:**
  - the production A-3 + periodic diving configuration (`A3dive`: root LP4
    dive, a dive every 200 nodes, ≤ 10% of time);
  - parent-basis warm starts, 1 thread;
  - one fresh spawned process per run, with the standard warm-up;
  - arm order shuffled per instance.
- **Cuts:**
  - **root only**, one round: the parity (zero-half) pool
    `tools/parity_inference.separate` at the root LP, valid by exact
    construction;
  - committed as global LP rows before the root solve
    (`LPBackend.commit_cuts`);
  - the encoder sees committed rows, the solver's native behaviour, so
    A-3's inputs change with the cuts.
- **Arms** (K = the size of the hindsight subset per instance):

  | Arm | Cuts |
  |---|---|
  | none | — (production baseline) |
  | full | the entire parity pool |
  | hind | cuts with dual > 1e-9 in the LP with the full pool (root-bound oracle) |
  | viol | top-K by violation |
  | eff | top-K by efficacy (violation / ‖a‖) |
  | effpar | greedy by efficacy with pairwise cosine < 0.8, K cuts |
  | rand | K uniformly random pool cuts (seeded) |

- **Node limits:** 2,000 medium; **1,000 hard** (to keep the sequential
  budget at about 2 h).
- **Recorded:**
  - LB, UB, open nodes, ordinary LP iterations and time per log row;
  - pool generation time;
  - hindsight acquisition time (one LP with the full pool), reported free
    and charged;
  - LP rows, encoder time and override diagnostics.
- **Metrics:**
  - gap closed = 100 (LB − L₀)/(U − L₀), where L₀ is the cut-free root LP
    and U the best of all arms' incumbents and the SCIP reference
    (`cg_headroom.jsonl`);
  - fixed-node LB at 250, 500, 1,000 (and 2,000 medium);
  - LB at matched ordinary LP iterations (the no-cut arm's iterations at
    1,000 nodes);
  - **equal time:** LB at T_eq (the no-cut arm's wall time at its node
    limit), with cut-generation time (and acquisition for hind-charged)
    added to each arm's clock;
  - the change in mean LP time per node.
- **Screen** (n = 5 per tier, development only):
  - "improves fixed-node progress" = mean Δ vs none at 1,000 nodes > 0,
    with Δ > 0 on ≥ 4/5;
  - same rule at equal time.
- **Decision (user's table):**

  | Outcome | Decision |
  |---|---|
  | no subset improves fixed-node progress | deprioritise this cut pool |
  | fixed-node gain, equal-time loss | investigate overhead |
  | classical selection (viol / eff / effpar) wins at equal time | retain cuts as a solver component |
  | hind substantially beats classical at equal time | investigate learned selection |
  | tree-level gain with limited root lift | proceed with E2 and successor-state prediction |

- **Qualification:** hind is a root-bound oracle, not a search-performance
  oracle. If another subset wins while hind loses, Path E stays viable.
  Maximum violation does not imply maximum gap closure.

## B + D — choosing among existing valid bases at deep nodes

- **Instances:** medium 1600–1601 and hard 1600–1601 (about 200 deep nodes
  each).
- **Trajectory recording:**
  - A-3 without diving, parent-basis warm starts;
  - for every processed node LP, record its bounds, the warm basis it
    used, the optimal basis it returned, and its parent.
- **Candidate bases**, only those available before the node is solved:
  - (1) parent (production);
  - (2) grandparent;
  - (3) most recently solved node;
  - (4) an already-processed sibling, where available;
  - (5) the structurally nearest of the last 50 processed nodes (minimum
    Hamming distance of the fixings), excluding the parent;
  - (6) the hindsight-fastest of (1)–(5).
- **Timing:**
  - for each sampled deep node (depth > 3), the identical LP (same bounds,
    same rows) is re-solved from each candidate on one cleared HiGHS
    instance;
  - **3 selection repetitions and 3 independent evaluation repetitions**,
    interleaved in random order;
  - the hindsight winner is chosen on the selection repetitions and scored
    on the evaluation repetitions.
- **Charged costs:**
  - retrieval (Hamming scan) and basis installation are timed;
  - there is no learned inference (D would only add a cost on top).
- **Reported:**
  - the median and mean paired LP time saved vs parent, for each rule and
    for hindsight (evaluation repetitions), with time-win rates;
  - iterations saved;
  - the potential node-level saving relative to the total node LP time.
- **Decision:**
  - if hindsight selection among existing bases saves < 5% of LP time after
    charging retrieval, close B + D;
  - if a simple rule already captures most of it, it is an engineering win
    without a learned selector;
  - a learned selector is justified only if hindsight ≫ the best rule.

## Amendment (2027-01-02, during the hard tier)

- The full-pool arm on hard (about 580 dense cuts) ran over 90 min without
  reaching 1,000 nodes on instance 1601. Hard 1600 took about 30 min.
- Full-pool runs on hard are therefore capped at **1,200 s wall time**.
- This keeps the pre-registered equal-time comparison, since the no-cut
  arm's time T_eq is about 2 min. Fixed-node checkpoints are reported where
  they are reached.
- Medium (all arms) and hard 1600 (all arms, uncapped) were already
  complete. No other arm is affected.

## Results (2027-01-02)

### E3 — root parity cuts in A-3 + diving

Data: `results/interventions/e3.jsonl` (70/70 runs, sequential, load
≈ 1.0), `e3_prep.jsonl` and `e3_report.txt`. Gap closed as % of (U − L₀).
K = 12–16 cuts (medium) and 19–24 (hard).

| Δ vs no cuts | Medium @1,000 | Medium equal time | Hard @1,000 | Hard equal time |
|---|---|---|---|---|
| full pool (about 285 / 583 cuts) | −3.32 (0/5) | −32.7 (0/5) | −1.63 (0/5) | −14.9 (0/5) |
| hind (root-bound oracle) | −0.04 (2/3) | −0.95 (0/5); charged −1.01 | −0.52 (0/5) | −0.92 (0/5); charged −0.97 |
| viol | **+0.07 (4/1)** | −0.95 (0/5) | −0.45 (0/5) | −0.89 (0/5) |
| eff | −0.06 (2/3) | −1.72 (0/5) | −0.53 (0/5) | −1.06 (0/5) |
| effpar (1 cut: the dense cuts are nearly all parallel) | −0.07 (2/3) | −0.43 (2/3) | −0.47 (0/5) | −0.57 (0/5) |
| rand | +0.02 (3/2) | −0.82 (0/5) | −0.38 (1/4) | −0.99 (0/5) |

- The no-cut baseline reaches 39.3% (medium @1,000) and 17.8% (hard
  @1,000).
- Root lifts are 0.27–0.72% (medium) and 0.09–0.23% (hard).
- LP time per node: full pool ×3.9 (both tiers); K-cut arms +8–21%.
- **Decision (pre-registered table): "no subset improves fixed-node
  progress" → deprioritise this cut pool.**
  - The one fixed-node pass (medium `viol`, +0.07 on 4/5) is negligible
    and loses at equal time.
  - At equal time every arm loses on both tiers.
- **Confound (reported, not tested):** A-3's encoder sees committed cut
  rows (the native solver behaviour), but A-3 was trained without cuts.
  - On hard, a **single** cut (`effpar`, root lift 0.09%) costs −0.47
    points at 1,000 nodes on 5/5 instances. That is far more than its
    relaxation effect could explain.
  - Much of the hard-tier loss is therefore likely policy disruption, not
    a weaker search. An arm with cuts hidden from the encoder would
    separate the two; it was not pre-registered or run.
  - The medium result, with cuts of negligible value, is less affected.

### B + D — choosing among existing bases at deep nodes

Data: `results/interventions/bd_basis.jsonl` and `bd_report.txt`:
- 600 / 300 deep nodes;
- 3 selection + 3 evaluation repetitions;
- all candidate re-solves reach the same objective (asserted).

| Mean LP time saved vs parent | Medium (parent 11.6 ms) | Hard (parent 80.1 ms) |
|---|---|---|
| grandparent | −24.3% (wins 9%) | −24.8% (10%) |
| most recent | −140% | −132% |
| sibling (available 49%) | −30% | −28% |
| nearest of last 50 (retrieval 0.2 ms charged) | −87% | −69% |
| **hindsight (selected on independent repetitions)** | **−0.4%** (wins 6%) | **−2.7%** (wins 5%) |

- The parent basis is already the best available basis. Hindsight
  selection among existing bases only picks timing noise.
- **Decision: < 5% → close B + D.** There is no learned-selector headroom
  on this route.

## E3.1 — encoder isolation (user-approved 2027-01-02; committed before execution)

**Arms** (reusing the E3 runs: same code path, seeds, node limits and
sequential protocol):

| Arm | LP gets cuts | Encoder sees cut rows | Source |
|---|---|---|---|
| none | no | no | E3 |
| effpar (1 cut) | yes | yes | E3 |
| **effpar_hidden** | yes | **no** | new |
| hind | yes | yes | E3 |
| **hind_hidden** | yes | **no** | new |

**Hiding:**
- The LP keeps the cut rows. The encoder graph is built from the original
  (A, b) only (no cut constraint nodes or edges).
- Row-level LP features (slack, duals) passed to the encoder and to A-3's
  observation features are restricted to the original rows.
- The reoptimised LP solution (x, reduced costs, candidate set) is the real
  one with cuts.
- Indirect effects through the LP solution therefore remain.

**Extra diagnostics in the hidden arms:**
- At every encoder call (depth ≤ 3), the visible-cut encoding is also
  computed on the identical LP state.
- Reported:
  - cosine of z;
  - mean row cosine of h;
  - A-3 policy top-1 agreement over the fractional candidates;
  - max |Δ logit|.
- LP and encoder time are reported separately.

**Metrics:** as E3 — fixed-node 250 / 500 / 1,000 (and 2,000 medium) and
equal time (no-cut T_eq, generation charged). n = 5 per tier; screen rule as
E3.

**Decision (user's table):**

| Finding | Interpretation |
|---|---|
| hidden arms still lose vs none | deprioritise parity cuts |
| hidden arms restore baseline | encoder interference plausible; no demonstrated cut benefit |
| hidden arms improve fixed-node progress (mean > 0, ≥ 4/5) | investigate cut-aware representations |
| hidden arms improve equal-time progress (mean > 0, ≥ 4/5) | reopen learned cut intervention |

World-model attribution would still need a separate matched experiment.

### E3.1 result (2027-01-02)

20 new runs (hidden arms), with the E3 runs reused. Source:
`results/interventions/e3_report.txt` (E3.1 section). The diagnostic
visible-encoding time is subtracted from the hidden arms' clocks.

| Δ vs no cuts | Medium @1,000 | Medium equal time | Hard @1,000 | Hard equal time |
|---|---|---|---|---|
| effpar (1 cut, visible) | −0.07 (2/3) | −0.43 (2/3) | **−0.47 (0/5)** | −0.57 (0/5) |
| **effpar_hidden** | +0.01 (1/0) | −0.59 (1/3) | **−0.03 (3/2)** | −0.23 (2/3) |
| hind (12–24 cuts, visible) | −0.04 (2/3) | −0.95 (0/5) | **−0.52 (0/5)** | −0.92 (0/5) |
| **hind_hidden** | +0.01 (2/1) | −1.02 (0/5) | **−0.02 (3/2)** | −0.45 (1/4) |

**Same LP state, encoder with vs without cut rows** (75 encoder calls per
arm and tier):

| | Medium, 1 cut | Medium, hind | Hard, 1 cut | Hard, hind |
|---|---|---|---|---|
| cosine of z | 0.89 | 0.72 | 0.92 | 0.77 |
| cosine of h | 0.75 | 0.58 | 0.86 | 0.72 |
| **A-3 top-1 agreement** | **40%** | **47%** | **55%** | **40%** |

**Reading:** per the pre-registered table, **hiding the cuts restores
baseline performance → encoder interference is plausible, but there is no
demonstrated cut benefit.**
- The hard-tier losses from visible cuts disappear when the encoder does
  not see them.
- Visible cut rows change A-3's choice on 45–60% of encoder calls.
- Cuts still lose at equal time, through LP cost. Fixed-node gains are
  about 0.
- Parity cuts stay deprioritised.
- A cut-aware, graph-changing representation is a **future-work**
  direction, not supported by a measured benefit here.
