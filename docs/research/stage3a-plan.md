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
