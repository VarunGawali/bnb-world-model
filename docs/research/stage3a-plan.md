# Stage 3A — counterfactual directional LP-response predictors: audit, design, cost (DRAFT for approval)

Written 2026-12-30. No data collected, nothing trained. The inference benchmark
is the only experiment run (`tools/stage3_infer_bench.py`,
`results/stage3/infer_bench.json`).

Teacher and controller, fixed by Stage 1 + Stage 2C:
- one-step product SB over A-3's top-3;
- SB3 vs A-3 is +0.73 / +0.68 pts at 1,000 nodes, 8/8 instances;
- the two-step regret objective is retired from model selection.

## 1. Data audit — nothing existing is usable as training data

| Dataset | Inputs A-3 sees | Both directional gains | Successors | Basis mode | Seeds | Verdict |
|---|---|---|---|---|---|---|
| `checkpoints/latent_corr/medium_*.npz` (9.0 GB) | full v3 h, z, var/con features per node | no | parent links, chosen action only | legacy (collected 2026-12-28, before the fix) | 1300–1311 (train), 750051–060 (dev) | no labels; rc/basis-status inputs history-dependent |
| `results/latent_prop/offline_medium.jsonl` | no | product score only (880 nodes) | no | legacy | 750051–060 | no |
| `results/latent_corr/shallow_sb_dev.jsonl` | no | product score only | no | legacy | 750051–060 | no |
| `results/latent_corr/neartie_medium.jsonl` | ids only | **yes, A-3 top-5, 19,850 nodes** | kid ids | parent | 750100–109 | evaluation-only: ideal held-out label set, no inputs |
| `stage1/2/2C_*.jsonl` | ids only | Stage 2: all candidates + children (128 nodes) | yes (Stage 2) | parent | 7504xx | held out (as requested) |
| lab `data/sb_product` (job 009c) | v3 encoder inputs | product score only | partial | legacy | 1200–1239, 1300–1311 | not here; no directional gains |

- No dataset has A-3's pre-branching inputs **and** both directional gains for
  the same shortlisted candidates.
- Everything for Stage 3 must be collected fresh, under the corrected parent
  basis. Old dual-derived inputs (rc, basis status) were history-dependent:
  `collector_basis_audit` found 43.8% of nodes affected.
- Collection runs in the cloud on CPU. It needs the v3 checkpoint and the
  Stage B heads, which are both here. No lab PC is needed.

## 2. Information contract and features

Per shortlisted candidate j, exactly A-3's deep-scorer input, already built at
the node (277 dims):
- the anchor's h row for j (128);
- the anchor z (128);
- 21 current-LP features (`_feat`: 9 observation columns, their change vs the
  parent, action flag, direction, Δobj).

Optional node globals (cheap, all available pre-branching): depth, nF,
(U − v)/|v|, and A-3's logit and rank for j. Nothing from any child LP is
used at inference.

## 3. Collector (to write after approval)

- Medium training instances, seeds **1600–1639** (train) and **1640–1649**
  (validation, model selection). A repository search found no earlier use of
  1600–1699.
- 2,000 nodes each, parent basis.
- Trajectory policy:
  - half the instances on A-3's trajectory;
  - half on C2SB3's trajectory (the deployed controller lies between).
- At every deep node (depth > 3, ≥ 2 fractional):
  - the stored 277-d inputs, A-3 logit and rank for **A-3's top-5**;
  - both directional gains (Stage 2 definition, capped, infeasible = cap);
  - probe status;
  - node globals.
- Per child of the top-5 (successor and auxiliary targets):
  - status, LP value, nF, integral/closed flags;
  - the child's 9 observation columns for the parent's top-5 rows;
  - A-3's logits at the real child for the parent's top-5 (≈ 1.2 ms per
    child, as in Stage 2).
- Real child encodings (full v3 encoder) for both children of A-3's top-1 at every 20th deep node (JEPA-note direction test; §6b).
- Integrity check (pre-registered): on a C2SB3-trajectory instance, the
  product argmax over the stored top-3 gains must reproduce the solver's
  C2SB3 choice at 100% of nodes.

Cost:
- About 155 ms per node: 10 probes ≈ 142 ms (Stage 1 SB5: 284 s per 2,000
  nodes) plus about 12 ms of child A-3 scoring.
- So about 5.2 min per instance (plus about 3 min for the sampled child encodings), and 50 instances ≈ 7 CPU-hours.
- About 2.5 h wall with 3 parallel workers. Collection is not a timing
  result, so parallel runs are fine; RSS is about 3 GB per worker.
- Yield about 100k parents and 500k labelled (candidate, direction) pairs.
  Storage about 0.5 GB in float16 (gitignored); a manifest gets committed.

## 4. Matched arms (A-3 frozen; same inputs, data, budget)

| Arm | Model | Supervision | Purpose |
|---|---|---|---|
| A | A-3 | — | practical baseline |
| B | direct MLP 277 → H → H → 1 | regret-weighted within-parent ranking on log product | conventional imitation |
| C | direct MLP 277 → H → H → 2: (m, a) | robust regression on m, a + ranking on m | value of directional supervision |
| D | s = enc(x); s′_d = LN(s + T([s, e_d])) for d ∈ {0, 1}; g_d = softplus(dec(s′_d)) | regression on log g_d + ranking on the product of decoded gains | proposed action-conditioned transition |
| E | D with the direction embedding shuffled within parent during training | same | is the action used? |
| F | D + successor head on s′_d → child observation rows of the shortlist, child nF, closed, child A-3 logits | D + auxiliary successor loss | structural learning |
| G | D + decomposed LP-response supervision: decoder also predicts the four nonnegative terms (own rows, other rows, r⁺, r⁻) whose sum is g_d | D + per-term regression (sum-consistent) | mathematically structured supervision (added at 2026-12-30 review) |
| Oracle | exact C2SB3 | — | headroom |

- Capacity: B and C use width H_B so that their parameter count is within ±10%
  of D's (D at H = 128 has 102k parameters, so B/C at H ≈ 256 with 137k is
  the nearest). Both latency and parameters get reported.
- Targets:
  - m = (log(g0+ε) + log(g1+ε))/2 and a = (log(g1+ε) − log(g0+ε))/2, with ε = 10⁻³;
  - held-out gains are all ≥ 0.01, median 0.54, so the logs are well
    behaved.
- The product decision depends only on m. That is why direction accuracy is
  evaluated on its own, against the "always up" baseline, which is right on
  83.7% of Stage 2 pairs.
- 3 training seeds per arm. Early stopping and hyper-parameters are chosen on
  the validation instances only.

## 5. Inference cost (measured; CPU, 1 thread, untrained weights, median of 5,000 calls)

| Arm | H | Params | torch eager | torch.jit | numpy |
|---|---|---|---|---|---|
| B | 128 / 256 | 52k / 137k | 0.042 / 0.047 ms | 0.033 / 0.036 | 0.025 / 0.036 |
| C | 128 / 256 | 52k / 137k | 0.043 / 0.049 | 0.033 / 0.037 | 0.025 / 0.036 |
| D (6 batched transitions) | 64 / 128 / 256 | 35k / 102k / 335k | 0.104 / 0.117 / 0.232 | 0.059 / 0.080 / 0.131 | 0.094 / 0.077 / 0.272 |
| D + sibling context | 128 | 119k | 0.142 | 0.074 | 0.096 |
| Existing v3 Transformer dynamics, 6 steps | — | — | **5.04 ms** | — | — |

- Every lightweight arm is at or below 0.32 ms, inside the ≤ 0.5 ms target,
  so selective inference is not needed for cost reasons.
- The existing Transformer is 10× over budget. It stays only as an offline
  reference, not as a deployable arm.
- Measured cost is the head alone. The inputs are A-3's own and already
  built. Load was 0.2 before the run, no other process ran, and the thread
  check was clean.

## 6. Draft pre-registration (to finalise after approval)

**3B, offline** (validation 1640–1649 for selection; reported on held-out
`neartie_medium` labels where the inputs can be rebuilt, else on fresh
collected dev instances):
- top-3 product-SB regret and top-1 agreement with SB3;
- m and a error;
- direction-order accuracy vs "always up";
- D vs E (action dependence: E must be worse on asymmetry error, or the
  action conditioning is not used);
- a linear-probe reusability test: frozen D/F latents vs B/C hidden layers,
  predicting child nF, closed flag and the child's A-3 top-1 among inherited
  candidates.

**3C, solver** (fresh medium seeds, n = 8; same protocol as Stage 1/2C;
2,000 nodes; matched ordinary LP work):
- Arms A, B, C, D, E, F and C2SB3.
- Gate for a learned arm:
  - Δ LB vs A-3 at 1,000 nodes ≥ **+0.35 pts** (half of SB3's replicated
    +0.71);
  - Δ > 0 on ≥ 6/8 instances;
  - positive at matched work;
  - measured extra inference ≤ 0.5 ms per deep node.
- World-model claim: D or F beats the better of B and C by ≥ +0.10 pts on
  ≥ 6/8 instances. Otherwise the result is reported as learned strong
  branching.

**3D**: equal wall time (300 s) vs A-3 and A3dive. Only after 3C passes.

## 6b. Additions from `docs/research/cutworld-vs-jepa.md` (user's note, merged 2026-12-30)

1. **Existing-model direction test first (offline, 3B-0).**
   - Freeze the parent, branch variable and history.
   - Predict both children with the existing v3 dynamics before seeing either.
   - Score against the correct and swapped real child encodings on non-fixed
     variables (i ≠ j).
   - Report:
     - swapped − correct loss;
     - error vs copying;
     - shuffled action identity;
     - all aggregated by instance.
   - Real child encodings cost about 0.3 s each (`t_encode`). The collector
     therefore encodes both children of A-3's top-1 only at every 20th deep
     node: about 100 parents per instance, about 3 extra minutes per instance.
2. **Sparse structural action inputs, given to every learned arm (B–F)** so
   information stays matched. For (j, d), all computable before branching:
   - the changed bound;
   - |rows covered by j|;
   - for d = 0, the number of rows whose only fractional cover is j;
   - mean LP slack of j's rows.

   The sparse latent update of D/F additionally gets the equality flag i = j
   and a shared-constraint aggregate. Both are also offered to B/C as
   candidate-level features.
3. **Held-out reusability query:** fractional-set turnover at the child,
   predicted from the frozen latent by a linear probe (added to the 3B probe
   list).
4. **Budget:** the note's figures (0.74 ms for +0.25 pts, 1.4 ms for +0.5)
   and the user's table (0.74 / 1.10 ms for 50%) both sit above the measured
   head costs (≤ 0.3 ms). Feature extraction for the structural inputs is
   timed in 3C and counted.

## 7. Decisions needed before collection

1. Approve collecting on seeds 1600–1649 (about 2.5 h cloud CPU, no lab PC).
2. Collection on the top-5 (labels for ranking and k-ablations) vs the top-3
   (40% cheaper).
3. Trajectory mix: A-3 / C2SB3 50:50 (proposed).
4. Training (later approval) would also run in the cloud on CPU: small MLPs
   on about 100k parents, minutes per seed.

Not re-derived here: the user's retrospective budget table (0.41–2.13 ms).
The plan uses its ≤ 0.5 ms target.

## 8. Approved refinements and collection (2026-12-30, user review)

- Approved with these changes (implemented in `tools/stage3_collect.py`):
  - top-3 collection;
  - 50:50 A-3 / SB3 trajectories by seed parity: train 1600–1639 is 20/20,
    validation 1640–1649 is 5/5;
  - no sampled full-child encodes (the old Transformer's embedding-level
    direction test is dropped).
- **Four-term LP-response decomposition per resolved child**
  (`branch-response-theory.md` §3; parent dual y, r = c − Aᵀy, parent
  bounds): [y·s′ on rows of j, y·s′ on other rows, r⁺·(x′ − l), r⁻·(u − x′)].
  - The sum is checked against the raw gain in float64 before any
    quantisation.
  - Smoke test (750460/461, 200 nodes, 2,220 children):
    - |sum − gain| ≤ 1.9e-8;
    - parent strong-duality residual ≤ 1.9e-8;
    - no term below −1e-7.
  - Mean shares: own rows 52%, other rows 27%, r⁺ 22%, r⁻ ≈ 0. Set Cover
    variables seldom sit at their upper bound with negative reduced cost.
- **Structural features** (24, shared by every learned arm; `STRUCT_NAMES`):
  - local: own rows, duals, slack;
  - candidate-specific two-hop context: neighbour columns, their mass and
    reduced costs, second-hop rows' duals and tightness;
  - direction-specific: first-order priced extra cover (up); priced deficit,
    critical rows and cheapest reduced-cost repair (down).
  - The full parent LP state (x, y, rc, bounds) is stored per node, so an
    action-dependent global query (e.g. candidate attention over rows) can be
    built at training time without recollection.
  - Two-hop neighbourhoods are nearly global on this generator (about 78% of
    columns, 94% of rows in the smoke data). That limits how much locality
    alone can separate candidates.
- **Feature cost (end-to-end, recorded per node):**
  - vectorised sparse implementation, identical to the reference loop
    version at every smoke node;
  - standalone 0.37 ms median (p90 0.43 ms);
  - **inside the solver 0.7–0.8 ms median** (likely cache effects between LP
    solves).
  - With the head (0.03–0.13 ms), the full pipeline is currently above the
    0.5 ms target. To resolve at architecture review: trim or cache the
    two-hop terms, or accept the 1 ms conditional budget.
- Raw directional gains are kept alongside the capped ones. Fractional-set
  turnover is stored as a held-out successor query (never a training target).
- **Integrity checks** (smoke, then the two check instances run alone at full
  size):
  - the collector's trajectory is identical (nodes, bound, ordinary LP
    iterations) to the plain A-3 and C2SB3 solvers, so the stored gains are
    the solver's own probes;
  - the stored 277-d inputs reproduce A-3's logits (max error 2.6e-6).
- Data: `checkpoints/stage3/medium_<seed>.npz` (gitignored, about 13 MB per
  instance); manifest `results/stage3/collect_manifest.jsonl`.

## 9. Collection result and integrity (2026-12-31)

- Seeds 1600–1649, 2,000 nodes each, all 50 complete; manifest
  `results/stage3/collect_manifest.jsonl`; data `checkpoints/stage3/`
  (640 MB, not in git). Trajectories: train 20 A-3 / 20 SB3, val 5 / 5.
- 99,250 deep-node records (1,985 per instance), 595,500 probed children.
- Integrity (all pass):
  - check instances run alone: 1600 (A-3) and 1601 (C2SB3) identical to the
    plain solvers at 2,000 nodes (nodes, bound, ordinary LP iterations);
  - every child resolved: 0 infeasible, 0 unresolved;
  - |sum of four terms − raw gain| ≤ 1.6e-7, equal to the parent
    strong-duality residual max (LP tolerance, not the decomposition);
    smallest term −3e-9;
  - capped gains = min(max(raw, 0), cap) exactly (float32 storage);
  - stored choices match the trajectory rule on 99,250/99,250 nodes;
  - stored A-3 inputs reproduce A-3's logits within 4.3e-6;
  - no non-finite values; 0 thread violations; 50 distinct instances.
- Data statistics: term shares own rows 51.2%, other rows 25.5%, r⁺ 23.3%,
  r⁻ 0.0%. Capped gain quantiles 1/50/99%: 0.078 / 0.54 / 2.51; no zero
  gains. SB3 winner = A-3 top-1 at 45.5% of nodes.
- Cost (check instances, alone): structural features 0.76 ms median
  (p90 0.97 ms) — still above the 0.5 ms target; total collector cost about
  81 ms/node, dominated by the six probes.
- No training started (awaiting data review and architecture decision).

## 10. Feature trimming, end-to-end cost and final architecture (2026-12-31; for approval, no training)

User decision (2026-12-31): keep the **0.5 ms** primary target, 1 ms only as a
conditional fallback; trim/cache two-hop work while keeping local intervention
features and candidate-specific global context; same features for all learned
arms; no recollection; arm G keeps total-gain supervision.

### 10.1 Feature implementation (`bnb_wm/struct_features.py`)

- One implementation, `StructCache`:
  - a static per-instance cache, built once (25–38 ms): column neighbours,
    shared-row overlaps and second-hop rows;
  - per node, shared summaries (duals, tightness, slack, fractionality,
    positive reduced costs) feed one small product per static block;
  - HiGHS's row activity is reused online.
- It reproduces the collected `S` from the stored float32 parent state on
  instances 1600 and 1641: relative error ≤ 2.2e-7. Offline features for
  training are recomputed with the same function, so there is no train/serve
  skew.
- **Audit of all 99,250 collected nodes:**
  - constant: `rc_j` (top candidates are basic, so 0), `dn_n_critical_rows`
    (0) and `dn_repair_rc_estimate` (0). A deficit row covered by a
    fractional x_j always has another fractional cover with zero reduced cost.
  - exact duplicates: `up_bound_change` = 1 − x_j, `dn_bound_change` = x_j,
    and `n_rows_2hop` = m − `n_rows_j`.
- On this generator the two-hop rows are all of the other rows. The two-hop
  terms are therefore exactly "node-level global summary minus the
  candidate's own-row term": candidate-specific global information at shared
  cost. The general second-hop code is kept for other generators.
- **Predictor features: 18** (indices into `STRUCT_NAMES`):
  - 13 shared: 0, 2–11, 13, 14;
  - up: 16, 17;
  - down: 19, 20, 21.
- The repair term is not computed (`repair=False`). It costs 0.10–0.18 ms in
  the solver and carries no information here.

### 10.2 End-to-end incremental cost (`tools/stage3_overhead.py` → `results/stage3/overhead.json`)

Setup:
- Inside the A-3 solver, trajectory unchanged.
- 2 instances (750460/750461) × 1,000 nodes; 1,970 deep nodes.
- Run alone, 1 thread, thread check clean.
- One arm per node in rotation, so every stage runs cold right after the
  node's LP solve.
- Untrained weights, numpy forward.

Pipeline = structural features + gather/normalise (reusing A-3's own 277
inputs; exact, error 0) + head + ranking.

| Arm (width, params) | head | **pipeline median** | p90 |
|---|---|---|---|
| B (128, 54.5k) | 0.06 ms | **0.36 ms** | 0.43 |
| C (128, 54.7k) | 0.06 | **0.35–0.38** | 0.44–0.45 |
| D (88, 57.6k) | 0.19 | **0.51–0.52** | 0.58–0.60 |
| G (88, 57.7k) | 0.18–0.19 | **0.50–0.51** | 0.58–0.59 |

- Structural features alone: 0.25 ms median (p90 0.31). With the repair term
  it would be 0.42–0.44 ms.
- Not counted: rebuilding the 277 inputs from scratch (0.36–0.39 ms) is not
  needed, because the hook reuses A-3's own tensors.
- Cold-cache cost dominates. The same calls are 2–3× faster when warm (for
  example features 0.15 ms standalone).
- Choices that bring the cost down without changing the functions:
  - ReLU for every arm;
  - D/G's direction embedding folded into a precomputed per-direction bias
    (identical function, error 3e-7);
  - D/G matched to B/C by **parameters** (width 88 vs 128), not by width.
- **Result:**
  - B/C are inside 0.5 ms with margin.
  - D/G sit at the target: median 0.50–0.52 ms, p90 ≤ 0.60. That is well
    inside the 1 ms fallback.
- No further feature-optimisation experiments (per instruction). The 3C
  solver runs re-measure the actual overhead per arm.

### 10.3 Fourth decomposition term (training seeds 1600–1639, per child)

- r⁻ term > 1e-6 on 258 of 476,400 children (0.054%), > 5% of that child's
  gain on 21, maximum 21%. Share of total gain 6e-6.
- Judged negligible. Arm G predicts three components. All four stay in
  storage, and the formulation takes `n_comp` ∈ {3, 4}.

### 10.4 Final architecture (proposed for approval)

**Inputs, identical across learned arms (A-3 frozen):**
- X (277): A-3's own deep-scorer inputs for its top-3;
- the 18 structural features of §10.1;
- z-scored with training-instance statistics.

| Arm | Model | Supervision |
|---|---|---|
| A | A-3 | — |
| B | MLP 295 → 128 → 128 → 1 (ReLU) | within-parent ranking on log product (softmax over top-3 vs SB3 winner, weighted by the log-product regret of A-3's pick) |
| C | MLP 295 → 128 → 128 → 2: (m, a) | Huber on m, a + the same ranking loss on 2m |
| D | s = ReLU(W_e [X, shared]) (88); h_d = ReLU(T_s s + T_φ φ_d + b_d); s′_d = LN(s + T₂ h_d); ĝ_d = softplus(dec(s′_d)). φ_d = the direction's own features (up 2 / down 3, zero-padded); b_d = T_a e_d + b | Huber on log(ĝ_d + ε) per direction + the ranking loss on Σ_d log ĝ_d |
| E | D | D's loss, but per example and independently, with probability 0.5 the action inputs (e_d, φ_d) of the two directions are swapped while labels stay; correct inputs at evaluation |
| F | D + successor head on s′_d: child log nF, closed flag, child observation rows of the shortlist (3 × 9), child A-3 logits of the parent's top-3 | D + λ · successor loss |
| G | D with dec → 3 nonnegative components (softplus): own rows, other rows, r⁺; ĝ_d = their sum | D's total log-gain loss on the **raw total gain** (protects against non-unique decompositions under dual degeneracy; absorbs r⁻) + β · Σ_c Huber on components scaled by training s.d. |
| Oracle | C2SB3 | — |

Training settings:
- Targets: capped gains, ε = 10⁻³; m and a as in §4. Raw gains are kept for
  analysis.
- Data split:
  - training 1600–1639 (79,400 parents);
  - selection 1640–1644;
  - offline report 1645–1649 (mixed trajectories; never used for selection).
- Training (cloud CPU, after approval only):
  - Adam, lr 10⁻³, batch 256 parents, at most 30 epochs;
  - early stopping on selection-set product regret;
  - 3 seeds per arm.
- Only F and G get a grid: λ, β ∈ {0.1, 0.3, 1.0}, chosen on selection-set
  product regret. Everything else is fixed for all arms.
- Fractional-set turnover is never a training target.

### 10.5 Pre-registration (final draft)

**3B offline** (report on 1645–1649, aggregated per instance):
- product regret over the top-3 and top-1 agreement with SB3;
- per-direction log-gain error, m and a error, and direction-order accuracy
  vs "always up";
- D vs E:
  - directional error;
  - correct-child vs swapped-child error (E should lose its advantage on the
    correct child; the product is swap-symmetric, so product regret is not
    the test);
- successor quality, from linear probes on frozen s′_d (D/E/F/G) vs B/C
  hidden layers:
  - child nF, closed flag, child A-3 top-1;
  - turnover (a held-out query, never trained);
- G: per-component error.

**3C solver:**
- Fresh medium seeds **750490–750497** (unused), 2,000 nodes, parent basis,
  same protocol as Stage 2C.
- Arms A, B, C, D, E, F, G and C2SB3.
- Overhead measured per deep node.

Three separate claims, each with its own test:
1. **Learned SB works:** a learned arm vs A-3 has Δ LB ≥ +0.35 pts at 1,000
   nodes, Δ > 0 on ≥ 6/8 instances, and is positive at matched ordinary LP
   work.
2. **The dynamics contributes:** D, F or G beats the better of B and C by
   ≥ +0.10 pts on ≥ 6/8 instances, **and** its successor prediction is
   meaningful (beats E on correct- vs swapped-child error, and its probe beats
   B/C). Otherwise the result is reported as learned strong branching.
3. **Efficiency:** only at 3D, at equal wall time (300 s) vs A-3 and A3dive,
   inference included.

Gate conditions:
- Measured overhead: ≤ 0.5 ms median is primary. Up to 1 ms is allowed only
  if the arm's Δ at 1,000 nodes is ≥ +0.35 (the break-even table).
- 6/8 is a development screen, not a superiority claim.

## 11. Pre-training amendments (user approval 2026-12-31; committed before any training)

Architecture §10.4 approved with these corrections. No recollection, no
architecture sweeps and no feature optimisation. Training runs on cloud CPU.

1. **Ranking-loss weight.** Every parent gets a positive weight
   w_i = 1 + r_i / (r̄_train + 10⁻³). Here r_i = log P(SB3 winner) − log P(A-3 top-1)
   ≥ 0 under the exact scoring rule, and r̄_train is its mean over training
   parents. Nodes where A-3 is already right (45.5%) keep weight 1.
2. **Arm G targets.** Three nonnegative components: [own rows, other rows,
   R⁺ + R⁻]. Their sum equals the raw gain for every child (error ≤ 1.6e-7;
   terms below 0 by at most 3e-9 are clipped to 0).
   - Data check: raw gain never exceeds the cap (0 of 595,500), so capped =
     raw, and the identity holds against the total target too.
   - Total directional-gain supervision is kept (as in D).
3. **Arm F successor targets** (only stored fields):
   - per (candidate t, direction d):
     - child log(1 + nF) (Huber);
     - closed flag (BCE);
     - the child's 9 observation columns for the parent's shortlist
       (z-scored, Huber);
   - **inherited-candidate membership** for each other shortlist variable
     k ≠ t: 3 classes from `child_rank_of_top`:
     - not fractional at the child (integral or fixed; rank −1);
     - in the child's A-3 top-3;
     - fractional but outside it.
     The branched variable itself (k = t) and padded slots are masked. The
     child's A-3 logits are not used: they are only stored for the child's
     own top-3.
   - Fractional-set turnover is never a training target.
4. **Successor criterion** (held-out query, pre-registered):
   - Target: turnover τ = |F_child \ F_par| + |F_par \ F_child| per
     (candidate, direction), from `turnover`.
   - Probe, identical for every arm:
     - closed-form ridge (α = 1, standardised inputs), trained on the training
       instances' (candidate, direction) rows, evaluated on 1645–1649;
     - same probe-training budget for every arm.
   - Probe input, the same direction information for every arm:
     [rep·1(d = up), rep·1(d = down), one-hot d, φ_d]. φ_d is the
     direction's own structural features.
   - Representations:
     - latent arms: s′_d (88);
     - direct arms: the last hidden layer (128);
     - reference: an inputs-only probe on the raw 295 inputs in the same form.
   - **Pass** for latent arm L ∈ {D, F, G}: turnover MAE ≥ 5% lower than the
     stronger of B and C (averaged over the 5 reporting instances, models
     averaged over 3 seeds), and lower on ≥ 4/5 instances.
   - This is a development threshold. Claim 2 (dynamics contributes) needs
     this pass plus the 3C solver criterion.
5. **Scoring convention.**
   - The training stabiliser ε = 10⁻³ is used only inside log-gain losses.
   - Every evaluation (offline regret, selection, solver) uses the solver's
     exact SB3 rule on predicted gains: product of max(ĝ_d, 10⁻⁶), ties by
     A-3 rank.
   - B (scalar score): argmax, ties by A-3 rank.
   - C: ĝ_up = exp(m̂ − â) − ε and ĝ_down = exp(m̂ + â) − ε (clipped at 0),
     with a = (log g_down − log g_up)/2.
6. **Comparisons reported separately:**

   | Comparison | Question |
   |---|---|
   | C vs B | directional outcomes |
   | D vs C | explicit transition |
   | D vs E | direction understanding |
   | F vs D | successor supervision |
   | **G vs D** | **decomposition (theory)** |
   | **G vs C** | **structured vs direct outcome prediction** |

   If G beats C but ties D, the gain is not attributed to the decomposition.
7. **Losses** (fixed for all arms; regression and ranking weighted 1 : 1):
   - Huber (δ = 1) on log(g + ε) targets;
   - ranking = weighted softmax cross-entropy over the parent's valid
     candidates vs the SB3 winner;
   - the ranking score is the arm's predicted log product (B: scalar output).
   - Arm E swaps the action inputs (e_d, φ_d) of the two directions with
     probability 0.5 per (parent, candidate), independently, during training
     only.

## 12. Stage 3B offline result (2026-12-31)

Setup:
- `tools/stage3_train.py`, protocol of §10.4/§11 unchanged: 30 runs (B–E ×
  3 seeds; F, G × 3 hp × 3 seeds), cloud CPU, 3.5 min in total.
- Analysis: `tools/stage3_offline_analyze.py` →
  `results/stage3/offline_analysis.txt`.
- Selected hp: F λ = 0.3, G β = 0.3.

**Product regret over A-3's top-3** (exact SB3 rule, log units, reporting
instances 1645–1649; A-3 0.1815, SB3 0):

| Arm | Regret | Recovered vs A-3 | Better than A-3 |
|---|---|---|---|
| B | 0.1727 | 4.9% | 4/5 |
| C | 0.1708 | 5.9% | 4/5 |
| D | 0.1700 | 6.3% | 4/5 |
| E | 0.1734 | 4.5% | 4/5 |
| F | 0.1696 | 6.6% | 4/5 |
| G | 0.1673 | 7.8% | 4/5 |

**Comparisons:**

| Comparison | Δ regret | Wins |
|---|---|---|
| C vs B | −0.0019 | 3/5 |
| D vs C | −0.0007 | 3/5 |
| D vs E | −0.0034 | 4/5 |
| F vs D | −0.0004 | 2/5 |
| **G vs D** | −0.0027 | **2/5** (not attributable to the decomposition) |
| G vs C | −0.0034 | 4/5 |

**Direction is learned:**
- D direction accuracy 0.910 vs E 0.590 (always-up 0.832; C 0.931);
- swapped − correct child error: D +0.98 vs E +0.07;
- D's directional error is lower than E's on 5/5 instances.

**Successor criterion: FAIL for D, F and G.**
- Turnover MAE reduction vs C: +0.5%, +0.7% and +0.1%. The threshold was
  ≥ 5%.
- The inputs-only probe (4.18) beats every learned representation (4.30–4.39).

**Diagnostics (post hoc, explanatory only):**
- Selection regret is best at epochs 0–3 in every run, while training loss
  keeps falling: poor generalisation across instances, from 40 training
  instances.
- Within-parent standard deviation of the true m is 0.13. The predicted m
  error is 0.21.
- Within-parent correlation of predicted vs true m is 0.35–0.37 (A-3's rank:
  0.24).
- So the models capture direction and gain level but resolve little of the
  within-parent product ordering.

**Status:** Stage 3C not launched, awaiting review (as instructed).

## 13. Post-hoc ranking diagnostic — EXPLORATORY (2026-12-31; not pre-registered)

Setup:
- Script `tools/stage3_rank_diagnostic.py` → `results/stage3/rank_diagnostic.txt`
  / `.json`.
- Existing checkpoints only (F, G at hp 0.3), 3 seeds; per-instance means,
  split by trajectory. Stage 3C is on hold.
- m is half the log of the exact SB3 product.

Findings (reporting instances unless noted; the trajectory split shows the
same pattern):
1. **Centred, not shared, error dominates.**
   - m RMSE 0.25–0.27 = shared 0.17–0.19 + centred 0.18–0.20.
   - The centred error alone exceeds the true within-node s.d. (0.132), and
     the centred correlation is 0.35–0.36.
   - Shared calibration does not explain the weak ranking.
2. **Pairwise ordering:**
   - accuracy 0.614–0.620 vs A-3's 0.598;
   - the predicted pairwise-difference error (0.25–0.27) is larger than
     predicting "no difference" (0.181).
3. **By winner margin:** gains are spread over all quartiles, not
   concentrated at near-ties. Agreement with SB3 rises only from 0.40 (Q1) to
   0.58 (Q4).
4. **Corrections vs damage:**
   - A-3 is wrong on 53.6% of nodes; arms switch away from A-3 on 56–59%;
   - they fix 42–43% of A-3's wrong nodes but break 45–48% of its right
     ones;
   - gain 0.087–0.090 vs damage 0.074–0.079 (net +0.009 to +0.014; G
     damages least).
   - Switching is close to indiscriminate. A switch-only-when-right oracle
     would bank about 0.088 (about 48% of A-3's regret), so selective
     intervention has headroom if confidence can be estimated.
5. **Generalisation:**
   - recovery on training instances 13–18% vs selection 2–6% and report
     5–8%. That is a cross-instance gap.
   - Even in-distribution only about 15% is recovered (checkpoints
     early-stopped at epochs 0–3), so information and resolution also limit.
6. **G components, centred within node:**
   - own rows: R² +0.72 (predictable);
   - other rows: R² −0.20; R⁺ + R⁻: R² −0.04 (no better than the node
     mean);
   - those two carry about 68% of the centred total error.
   - The candidate-specific global/redistribution part of the LP response is
     the unresolved part. This is consistent with the odd-cycle argument
     (theory note) that local information cannot separate candidates.

## 14. Verification of `comparative-branch-response.md` and draft saved-data analyses (2026-12-31; not run)

**Claims checked (analytically; no runs):**
- Price identity: correct.
  - The child changes only j's box, so D_child(y) = D(y) + max(±r_j(y), 0).
  - Strong duality gives gain(j, ±) = max_y [max(±r_j, 0) − δ(y)].
  - Any fixed y gives a valid lower bound on the gain. An infeasible child
    means an unbounded dual, i.e. gain = cap.
- Σ_{i<j}(e_i − e_j)² = K Σ(e_i − ē)²: correct.
  - Note: the A-3-anchored loss Σ_{j≠a}(e_j − e_a)² is not this; it omits
    the challenger–challenger term, as the note says.
- The 2η / η regret bounds: correct, because the A-3 option has an exact zero
  advantage.
- Calibration arithmetic: correct (implied prediction s.d. 0.186, LS scale
  0.26).
- Aggregates quoted: correct (84% cancellation = 0.0735/0.0877; 67.3% =
  36.2 + 31.1).
- Data caveat for the price feature offline: the stored history holds only
  **recorded deep nodes** (depth > 3, ≥ 2 fractional). Shallow-node duals
  were not stored, so the offline history is a subset of what an online
  cache would hold.

**Draft analysis A — selectivity of frozen G** (selection instances 1640–1644
only; 3 seeds; C as comparator):
- per parent: challenger ĵ = argmax_{j≠a} L̂_j, predicted advantage
  Δ̂ = L̂_ĵ − L̂_a, realised Δ = L_ĵ − L_a (exact rule);
- sort parents by Δ̂ and report net gain per parent vs coverage
  (abstentions = 0), against random thinning of the same switches (linear in
  coverage);
- outputs:
  - the curve;
  - the best τ on selection instances, and its net gain vs the Δ̂ > 0 rule;
  - net gain at 10/25/50% coverage vs random thinning, aggregated per
    instance.
- Descriptive only. τ is never touched on 1645–1649.

**Draft analysis B — cached-price global feature** (training + selection
instances; no fitting):
- per recorded node t and candidate j:
  ĝ±_j = max(0, max_{s ∈ H_t} [max(±r_j(y_s), 0) − δ_t(y_s)]);
  - δ_t uses node t's bounds (from `par_bits`) and v_t;
  - H_t = the current dual + the 64 most recent earlier recorded nodes of
    the same instance (sensitivity: all earlier recorded nodes);
- checks:
  1. fraction of candidates with ĝ > 0;
  2. validity: ĝ ≤ true raw gain + 1e-4 (violations mean a sign/row error or
     float32 noise);
  3. within-node variation across candidates;
  4. within-node centred correlation of the feature with the true m;
  5. its correlation with frozen G's centred residual (true − predicted m),
     i.e. information G lacks;
  6. the same for the true other-rows and R⁺ + R⁻ components.
- Proposed bar to justify modelling with it: nonzero on ≥ 20% of
  candidates **and** centred residual correlation ≥ 0.10 on ≥ 4/5 selection
  instances. Otherwise the feature is dropped, per the note's failure
  condition.

## 15. Analyses A and B — approved refinements, recorded before execution (2026-12-31)

Exploratory diagnostics on saved data and frozen checkpoints only.
1645–1649 are not used for any threshold. Script:
`tools/stage3_analysis_ab.py`.

**A — selective intervention** (selection instances 1640–1644; G at hp 0.3
and C; 3 seeds; per-instance aggregation):
- Per parent:
  - challenger ĵ = argmax_{j≠A-3} L̂_j;
  - Δ̂ = L̂_ĵ − L̂_A-3; realised Δ = L_ĵ − L_A-3 (exact rule).
- Coverage: switch on the top c of parents by Δ̂, using a pooled threshold
  over the selection instances per seed, for c ∈ {5, 10, 20, 30, 50}%, plus
  unrestricted (Δ̂ > 0, the arm's own policy).
- At each c: net, gain (Δ⁺) and damage (Δ⁻) per parent, abstentions = 0.
  Compared with random thinning of the unrestricted switches to the same
  count (expected value: count ratio × the unrestricted gain/damage), per
  instance and pooled.
- Calibration: Δ̂ deciles → mean Δ̂ and mean realised Δ.
- Oracle E[max(0, Δ_G)] for selecting between frozen G's challenger and
  A-3.
- **A positive** if at some c ≤ 50%:
  - net ≥ 1.5 × the unrestricted net (pooled), and
  - net exceeds random thinning at that c on ≥ 4/5 selection instances.

**B — cached-price global feature** (training 1600–1639 and selection
1640–1644; no fitting):
- Per recorded node t, candidate j and direction ±:
  ĝ± = max(0, max_{s ∈ H} [max(±r_j(y_s), 0) − δ_t(y_s)]);
  - r(y) = c − Aᵀy, D_t(y) = bᵀy + Σ_free min(0, r) + Σ_{fixed to 1} r;
    δ_t = v_t − D_t;
  - prices y_s only from earlier recorded nodes of the same instance
    (processing order), plus the current dual.
  - Any y ≥ 0 gives an exact lower bound, so ĝ ≤ true gain up to the float
    error in v_t.
- History H, five settings:
  - current only (sanity: ≈ 0);
  - current + previous 8, 32 or 64 (64 is the proposed deployment);
  - current + all previous.
- Nonzero threshold: 1e-4.
- Metrics per setting, per instance:
  1. fraction of candidates with ĝ > 1e-4 (either direction; each
     direction);
  2. validity violations (ĝ > true raw gain + 1e-4);
  3. how often the feature differs across a node's candidates;
  4. raw directional correlation with the true gain;
  5. **primary:** the within-node centred correlation of raw ĝ_d with
     frozen G's raw directional residual (g_d − ĝ^G_d), pooled over
     directions;
  6. the same on the floored log-product scale (m_price with ε = 1e-3),
     also restricted to nodes where the feature is nonzero;
  7. pairwise: Δ^price_ij vs true Δm_ij (ordering accuracy where the feature
     differs) and vs G's residual differences;
  8. compute and memory from operation counts.
- G residuals on training instances are in-sample. The bar uses selection
  instances only.
- **B positive (H = 64):** nonzero on ≥ 20% of candidates **and** primary
  correlation ≥ 0.10 on ≥ 4/5 selection instances.

**Next direction** (user's table): A+/B+ combine; A+/B− selective
intervention + relative supervision; A−/B+ dynamics representation; A−/B−
reconsider representation and information. A negative B rejects only this
approximation.

## 16. Analyses A and B — results (2026-12-31; exploratory)

Script `tools/stage3_analysis_ab.py` → `results/stage3/analysis_ab.txt` /
`.json`. Criteria as in §15; selection instances only; 1645–1649 untouched.

**A — selective intervention: POSITIVE (G and C alike).**
- G at a pooled coverage threshold:

  | Coverage | Net | Gain | Damage | Random thinning (net) | Beats random |
  |---|---|---|---|---|---|
  | 5% | 0.0108 | 0.0150 | 0.0043 | 0.0008 | 5/5 |
  | 10% | 0.0170 | 0.0268 | 0.0098 | 0.0017 | 5/5 |
  | 20% | 0.0224 | 0.0465 | 0.0242 | 0.0034 | 5/5 |
  | 30% | **0.0249** | 0.0646 | 0.0397 | 0.0050 | 5/5 |
  | 50% | 0.0163 | 0.0940 | 0.0777 | 0.0084 | 5/5 |
  | unrestricted (57.5%) | 0.0096 | 0.1035 | 0.0940 | — | — |

  - Best: 30% coverage, net 0.0249 = 2.6× unrestricted, about 13.6% of
    A-3's selection regret (0.1827).
  - Confidence removes damage faster than gain: at 10%, damage/gain is 0.37
    vs 0.91 unrestricted.
  - Per-instance: 1640's unrestricted net is negative (−0.010) but turns
    positive at ≤ 30% coverage.
- C is nearly identical (best 0.0238 at 30%). **Selectivity is not
  world-model-specific.**
- Calibration: predicted advantages are overconfident by about 3–6×.
  Realised Δ is positive only in the top 3 deciles (+0.025 / +0.054 /
  +0.170), while predictions are positive from the 5th decile.
- Oracle E[max(0, Δ_G)] = 0.1408 (77% of A-3's regret).
- Caveat: the coverage was chosen on these same selection instances.
  Confirmation needs the reporting or fresh instances.

**B — cached-price feature: NEGATIVE (fails sharply, not marginally).**
- Nonzero on 0.0% of candidates for current, 8, 32 and 64 vectors, and
  0.1% with all history.
- 0 validity violations. Current-dual sanity: max |δ_t| = 3.8e-6.
- Primary correlation ≈ 0 wherever defined.
- Cause (checked on 1640 and 1643):
  - the best of the previous 64 price vectors still has a dual shortfall
    δ_t ≈ 3.0 at the current node (p10 1.3);
  - true gains are ≈ 0.55 (median);
  - so max(±r_j) − δ is never positive. This is the failure condition
    predicted in `comparative-branch-response.md`.
- Earlier nodes' prices are far from optimal for the current box. This
  rejects only this approximation (finite historical prices as exact lower
  bounds). Global response prediction is not shown impossible.
- Cost had it worked: about 25k mult-adds per new price vector; about 64k
  per node for H = 64; 250 kB memory.

**Decision table: A positive, B negative → selective intervention and
relative supervision.** Selective gains are equal for C and G, so on current
evidence they come from the objective and controller, not the dynamics.

## 17. Next-step plan — Stage 3E: relative supervision + selective controller (DRAFT for approval; nothing run)

Follows the decision table (A positive, B negative). One training change and
one controller change. Encoder, latent transition, features, data and A-3 are
unchanged.

**What changes**
1. **Relative objective.** The winner cross-entropy is replaced by
   within-node centred squared error on the predicted log product
   L̂ = log(ĝ⁺ + ε) + log(ĝ⁻ + ε) against the exact floored L.
   - This is equivalent to all-pairs difference loss (§14), and its errors
     are priced in log units, so expensive mistakes cost more.
   - The existing directional Huber stays as an auxiliary (weight 1); for G,
     the component loss stays too (β = 0.3, already selected). No new grid.
2. **Selective controller.** Override A-3 only if Δ̂ = L̂_ĵ − L̂_A-3 > τ.
   τ maximises pooled net gain on selection instances 1640–1644 (per seed);
   it is never set on report or fresh instances.

**Arms (3 seeds each; same inputs, objective and controller)**

| Arm | Training | Purpose |
|---|---|---|
| C-rel + τ | new objective | direct predictor |
| G-rel + τ | new objective | structured world model |
| C + τ, G + τ | frozen 3B checkpoints, τ only | separates the objective's effect from the controller's |

D, E and F are not retrained.

**Step 1 — offline (about 5 min CPU)**
- Training, early stopping and τ on the existing split.
- Report on 1645–1649, labelled **exploratory**: those instances were already
  inspected in 3B, though never used for τ.
- Metrics:
  - net / gain / damage per parent;
  - coverage;
  - recovery of A-3's regret;
  - calibration deciles;
  - turnover probe (held-out successor query).
- **Proceed to Step 2 if:** the better rel arm recovers ≥ 15% of A-3's
  report regret **and** beats its frozen + τ counterpart on ≥ 4/5 instances.
- **World-model attribution needs both:**
  - G-rel net ≥ 1.10 × C-rel net on ≥ 4/5 instances, and
  - the §11 turnover criterion passes.

  If either fails, the result is reported as learned selective strong
  branching.

**Step 2 — solver confirmation (only if Step 1 passes; fresh seeds
750490–750497)**
- Arms: A-3, best rel arm + τ (and G-rel + τ if different), C2SB3 as oracle.
- 2,000 nodes, parent basis, Stage 2C protocol.
- Overhead measured per arm. Abstaining saves no inference, since all three
  candidates are always scored.
- Gate unchanged: Δ LB ≥ +0.35 at 1,000 nodes, ≥ 6/8 instances, positive at
  matched LP work.
- Honest expectation: about 14% offline recovery likely maps to well under
  +0.35. Step 2 is the test, and the gate is not moved.

**Parked (not proposed now)**
- The global-response bottleneck stays open: other-rows and reduced-cost
  terms have within-node R² ≤ 0.
- Historical prices failed (§16), and the tableau probe failed in Stage 2A
  (15 ms).
- Any new global query needs its own derivation and a saved-data test first.

**Cost:** Step 1 about 5 min of cloud CPU plus analysis. Step 2 about 2–3 h of
cloud CPU. No GPU, no lab PC, no new collection.

## 18. Stage 3E Step 1 — amendments (user approval 2026-12-31; committed before training)

Step 1 only. Existing data, CPU only. No architecture changes, no
hyper-parameter search, no collection. Step 2 waits for review.

1. **Reporting:**
   - Configurations:
     - frozen C and G (3B checkpoints, G at β = 0.3) and retrained C-rel and
       G-rel, 3 seeds each;
     - all reported **unrestricted** (override if Δ̂ > 0) and
       **thresholded** (Δ̂ > τ);
     - each from the same checkpoints.
   - Measures, per seed and per instance:
     - net, gain, damage, coverage;
     - recovery of A-3's regret;
     - calibration deciles (predicted vs realised Δ);
     - τ stability: τ and coverage per seed, plus selection-set net.
2. **Log-product conventions:**
   - Training: predicted and target both use L = log(g⁺ + ε) + log(g⁻ + ε),
     ε = 10⁻³ (C: L̂ = 2m̂; G: from ĝ).
   - Controller, τ selection and every evaluation: predicted and true both
     use the exact solver rule, log max(g⁺, 10⁻⁶) + log max(g⁻, 10⁻⁶).
3. **Objective:**
   - Within-node centred squared error on L over valid candidates.
   - Plus the arm's existing directional loss: C on m and a; G on log
     directional gains plus components at β = 0.3.
   - Early stopping on selection-set argmax regret, as in 3B.
4. **τ:**
   - per seed, the threshold on Δ̂ maximising pooled net gain over
     1640–1644;
   - candidates: Δ̂ quantiles at 1% coverage steps plus Δ̂ > 0;
   - never set on 1645–1649.
5. **Offline gate (unchanged):** the better rel arm + τ recovers ≥ 15% of
   A-3's report regret (3-seed mean, averaged over instances) **and** beats
   its frozen + τ counterpart on ≥ 4/5 instances.
6. **World-model attribution (robust to C ≤ 0), with thresholded nets,
   3-seed means on 1645–1649:** all of
   - G-rel net > 0;
   - G-rel net − C-rel net ≥ 0.10 × max(C-rel net, 0);
   - G-rel > C-rel on ≥ 4/5 instances;
   - the §11 turnover criterion (G-rel vs C-rel, ≥ 5% MAE reduction, ≥ 4/5).

   Otherwise: learned selective strong branching.

## 19. Stage 3E Step 1 — result (2026-12-31)

Scripts: `tools/stage3_train.py rel` (C-rel, G-rel; 3 seeds; about 30 s each)
and `tools/stage3e_analyze.py` → `results/stage3/stage3e_step1.txt` / `.json`.
Report instances 1645–1649 (exploratory). τ per seed on 1640–1644.

| Config | Mode | Net | Gain | Damage | Coverage | Recovery |
|---|---|---|---|---|---|---|
| C (frozen) | unrestricted / τ | 0.0108 / 0.0253 | 0.103 / 0.059 | 0.092 / 0.034 | 0.58 / 0.27 | 5.7% / 13.7% |
| G (frozen) | unrestricted / τ | 0.0142 / 0.0247 | 0.102 / 0.059 | 0.088 / 0.035 | 0.56 / 0.28 | 7.5% / 13.3% |
| C-rel | unrestricted / τ | 0.0308 / 0.0319 | 0.081 / 0.071 | 0.050 / 0.039 | 0.39 / 0.32 | 16.7% / 17.4% |
| G-rel | unrestricted / τ | 0.0336 / 0.0330 | 0.084 / 0.066 | 0.050 / 0.033 | 0.39 / 0.29 | **18.2% / 17.9%** |

- **Offline gate: PASS.** G-rel + τ recovers 17.9% and beats G + τ on 5/5
  instances. C-rel recovers 17.4% and beats C + τ on 5/5.
- The relative objective does most of the work.
  - Rel arms are already selective when unrestricted (coverage 0.39 vs
    0.56–0.58), and τ adds little (G-rel 18.2% → 17.9%).
  - Calibration improves sharply. On switched nodes, predicted vs realised Δ
    is about 0.18 vs 0.11 for G-rel, against 0.80 vs 0.09 for frozen G.
- τ is stable:
  - G-rel τ = 0.051–0.064, C-rel 0.021–0.053;
  - report coverage 0.24–0.39 per instance;
  - report net per seed: G-rel 0.032–0.034, C-rel 0.032.
  - Every rel config is positive on 5/5 instances.
- **World-model attribution: NOT ATTRIBUTED.**
  - G-rel − C-rel = +0.0012 (needs ≥ 0.0032);
  - G-rel better on 3/5 instances;
  - turnover +1.4% (lower on 5/5; needs ≥ 5%).
  - Result: learned selective strong branching.
- Step 2 (solver, fresh seeds 750490–750497) awaits approval.

## 20. Stage 3E Step 2 — frozen before fresh instances (2026-12-31)

Approved by the user. Choices are fixed before any access to 750490–750497.
- **Policies** (`results/stage3/stage3e_frozen_policy.json`; rule: per arm,
  the seed with the best selection-set thresholded net, and its τ):
  - **C-rel: seed 0, τ = 0.03457**;
  - **G-rel: seed 1, τ = 0.06413**;
  - normalisation: training statistics (`stage3e_norm.npz`).
- **Deployment** (`tools/stage3e_policy.py`, numpy):
  - at deep nodes (depth > 3, ≥ 2 fractional), over A-3's top-3;
  - A-3's own 277 inputs come from its call at the node (exact), plus
    `StructCache` features (HiGHS row activity);
  - decision: exact floored L; challenger = argmax over non-A-3 candidates
    (ties by A-3 rank); override iff L̂_j − L̂_A-3 ≥ τ.
  - Matches the trained torch models within 1.4e-6 on predicted gains.
- **Smoke test** (750460, 300 nodes; not a fresh seed):
  - both arms run; override rate 25% (G) and 31% (C);
  - rerank time per deep node about 0.7–0.8 ms after the one-off
    `StructCache` build. That is above the 0.36/0.51 ms benchmark, so overhead
    is reported as measured.
- **Arms:** A3, S3E_C (C-rel + τ), S3E_G (G-rel + τ), C2SB3 (exact SB3).
  - Fresh medium seeds 750490–750497; 2,000 nodes; parent basis.
  - One process at a time; arm order shuffled per instance (Stage 2C
    protocol, `tools/revalidate_controlled.py`).
- **Gates (unchanged)**, per learned arm vs A3:
  - Δ LB ≥ +0.35 pts at 1,000 nodes;
  - Δ > 0 on ≥ 6/8 instances;
  - Δ > 0 (mean) at matched ordinary LP work;
  - measured per-deep-node overhead ≤ 0.5 ms (≤ 1 ms allowed only together
    with the +0.35 pass).
- G vs C reported separately. A solver win does not overturn the failed
  Stage 3E offline attribution (§19). The 6/8 count is a development
  screen; equal-wall-time confirmation is separate.

## 21. Stage 3E Step 2 — solver result (2026-12-31): both learned arms FAIL the gate

Data: `results/stage3/stage3e_step2.jsonl` (32/32 runs) and
`stage3e_step2_analysis.txt`.
- Integrity: no hash mismatches, no thread violations, certification ok, and
  the root LP agrees across arms.

**Gap closed at 1,000 nodes vs A-3 (32.50%):**

| Arm | Δ @ 1,000 | Wins | At matched work | Overhead per deep node |
|---|---|---|---|---|
| S3E_C (C-rel + τ) | −0.008 | 5/8 | −0.005 (5/8) | 0.49 ms |
| S3E_G (G-rel + τ) | +0.052 | 5/8 | +0.054 (6/8) | 0.58 ms (over 0.5) |
| C2SB3 (exact SB3) | +0.497 | 8/8 | +0.436 (8/8) | — (probes, 5.6× wall) |

- **Gates:** S3E_C FAIL; S3E_G FAIL (Δ far below +0.35, 5/8, overhead over
  budget).
- At 2,000 nodes: C +0.066 (7/8), G +0.080 (5/8). Both stay small.
- G − C: +0.060 at 1,000 (5/3), +0.059 at matched work. Not a reliable
  difference at n = 8. This does not overturn the failed offline
  attribution (§19).
- Headroom share at 1,000 nodes: G 11%, C −2%. The proportional estimate was
  ≈ 18%.
- Overrides: C 33.8%, G 30.2% of deep nodes (offline coverage about 0.3,
  consistent).
- Wall time at 2,000 nodes: A-3 39.7 s, C 41.5 s, G 41.1 s.

**Interpretation:** the 18% offline regret recovery mostly did not reach
solver progress. Exact SB3's headroom (+0.50, 8/8) is confirmed again. The
learned one-step predictors, with or without the latent transition, do not
capture enough of it to matter. Stage 3E ends here. Per instruction, the next
work is theoretical: candidate-conditioned global LP-response representation.
