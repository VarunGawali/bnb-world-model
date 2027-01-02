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
