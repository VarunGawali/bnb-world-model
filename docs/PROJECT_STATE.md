# Project state

Last updated: 2026-12-30

## 1. Where things stand

- **2026-12-24 — first clear positive result.** The v3 policy (retrained on
  correct product-SB labels; the old labels were anti-fractional) ranks like
  strong branching on fresh nodes (SB loss 0.16 / 0.09 vs MF 0.66 / 0.58) and,
  in the solver on easy, builds 5× smaller trees than PC-0; the **hybrid**
  (neural branching to depth 3, PC-0 below) proves optimality **2× faster than
  PC-0** (27/30 instances, p = 3e-8). On the [fresh easy set](../results/v3_branching/easy_fresh_summary.md),
  depth 3 was faster on 29/30 (shifted time ratio 0.48). [Medium results](../results/v3_branching/medium_summary.md) are in §2.
- **Dynamics.** Jobs 018–020 found no measurable policy gain from the
  auxiliary loss. The corrected 021 model improved prediction accuracy.
  In the medium K = 2 comparison, imagining still raised the gap by 1.52
  points vs copying with the same completion-cost head (§2).
- **[Completion-cost diving](research/completion-cost-validation.md)** improved
  medium covers vs one LP dive. Four LP attempts were faster on CPU and
  cheaper on 19/30. On the shared GPU machine, job 020b favored the learned
  dive on 20/30 medium instances using its time window and first-LP fallback.
- **Deadline:** finish with a positive, honest result before the new year.
- **Write-up (2026-12-25).** The [21-page report](../paper/mtech_report.pdf)
  includes the final lab results and has no pending markers. Build in
  `paper/` with `latexmk -pdf mtech_report.tex` and TeX Live including
  algorithms and algorithmicx. The signature area is blank. The deck still
  predates these results.
- **Before submission.** In 020b the comparison credits the first LP
  result even when it misses the learned time limit (3/30 medium K = 2).
  The fully imagined runs in `medium.json` and `medium_cc_dive2.json`
  use different scoring heads, so their change cannot be attributed to
  transition training alone. See the [label audit](research/optimality-aware-diving.md).
- **Dive collector bug (found by Codex, fixed 2026-12-24):** all dives shared
  one root, but the loader reads the action from the parent, so other dives'
  first transitions had the wrong action (24/40 in Codex's sample). Fixed (own
  root per dive, protocol 2) with `tests/test_collect_dive_paths.py`. Job 017b
  used the old collector. Its output was discarded. Corrected
  job 021 finished after 020 using a new data folder. It trains the
  transition separately from the scoring head.

- **ICLR 2027 submission** (`paper/anonymous-submission.tex`) received ratings
  2, 1, 2 (reviewers Z9wQ, LPxe, u5bB). Main objections: small custom
  instances, weak baselines (no GCNN / PlanB&B), claims not supported by the
  evidence. An earlier submission also failed. The user decided **not to
  withdraw-and-forget**: the work continues toward a credible public result.
- **MTech report** (`paper/mtech_report.tex`) and **presentation**
  (`paper/MTP_Presentation_updated.pptx`, 28 slides) are updated to the
  corrected results, with constructive framing (positives first) and a
  current-goal slide.
- **Lookahead** still trails the policy on the recorded easy shortlist (§2).
  The v2 training fixes improved transition fit. The [backup review](research/tree-value-backups.md)
  proposes testing a remaining-work target on real children before deeper imagination.

## 2. Corrected results and baseline definitions

**Baseline audit (2026-12-23).** The saved easy solver row `results/v3/easy_mf.jsonl`
used product pseudocost branching (PC), updated from child LPs. The offline
`sb_imitation_eval.py` uses genuine most-fractional (MF). All 30 saved easy
runs evaluated PC with no SB probes. See [code and evidence](research/hybrid-branching-and-selective-inference.md#baseline-correction-before-interpreting-job-016).
**Verified for the medium / hard tables too (Claude, 2026-12-23):** the
`mf` row has been `{solver: classical, sb_init: 0, eta: 99}` since the
benchmark config was added (2026-11-13), and every version of
`ClassicalBnBSolver` since 2026-09-23 ignores `branch_mode` and scores
candidates with `pc.score` when no SB budget is set. So every **solver-level**
"MF / Most-fractional" row (tables below, zero-half and cut-policy studies,
the MTech report and deck) is **PC-0: product pseudocost, no SB
initialisation** (pseudocost sums start at 1, so with no observations every candidate scores f·(1−f): it *starts as most-fractional* and becomes pseudocost branching as child LPs are observed). Node-level MF and
the neural "MF-blend" rows use true fractionality. New solver comparisons
use `mf_true` for genuine MF and `pc0` for the historical rule.

**CPU pilot (2026-12-23, `ab760ea`).** [Branching and diving notes](research/branching-diving-pilot-2026-12-23.md).
Easy seeds 0, 2, 3 (30 instances), median primal gap to saved optima:
greedy 9.58%, root rounding 6.01%, single-repair k=1 / 4 dives 2.46% / 3.07%,
bounded directed dives 3.24% / 4.88%. Different work budgets. All 180 covers
independently verified. The seven branching rows passed a 32-node smoke run
on one instance with the old checkpoint. No v3 solver result yet.

Harness: `NeuralBnBSolver` / `ClassicalBnBSolver` after the time-limit fix,
checkpoint `phase4_final.pt`, generator seeds 0, 2, 3 (seed 1 was the dev
seed). **No method — SCIP included — proves optimality on any medium or hard
instance**, so everything is compared at equal time.

Metrics: primal gap = distance to the best solution any run found; proven gap
= distance to the run's own certified bound; primal integral = time-average of
primal gap; SGM nodes (shift 10) = throughput, not tree size.

**Medium (30 instances, 300 s)** — primal gap / proven gap / primal integral / SGM nodes

| Method | Primal | Proven | PI | Nodes |
|---|---|---|---|---|
| SCIP default | **0.73%** | 17.61% | — | 2,260 |
| SCIP branching-only | 1.00% | **17.05%** | — | 5,289 |
| PC-0 | 3.20% | 17.87% | **0.043** | 4,645 |
| SB-1 / SB-4 / SB-8 | 3.51 / 3.48 / 3.81% | 18.04 / 17.59 / 17.76% | .047/.053/.056 | 4,660/3,492/3,140 |
| Policy (imitation) | 6.11% | 23.25% | 0.066 | 2,711 |
| + MF-blend | 4.47% | 18.72% | 0.054 | 1,960 |
| + Cuts (attn) | 6.44% | 23.62% | 0.070 | 2,201 |
| + Rollout (K=3) | 6.70% | 24.01% | 0.073 | 1,209 |
| + Rollout+Size (K=1) | 6.12% | 23.13% | 0.069 | 1,867 |
| Neural-Best | 4.41% | 19.05% | 0.056 | 1,612 |

**Hard (15 instances, 600 s)**

| Method | Primal | Proven | PI | Nodes |
|---|---|---|---|---|
| SCIP default | 2.82% | 34.31% | — | 1,343 |
| SCIP branching-only | 2.07% | 34.09% | — | 970 |
| PC-0 | **0.81%** | **31.64%** | **0.019** | 2,307 |
| SB-1 / SB-4 / SB-8 | 1.79 / 2.49 / 2.86% | 32.46 / 33.79 / 34.09% | .028/.034/.043 | 1,830/588/465 |
| Policy (imitation) | 3.38% | 35.47% | 0.039 | 2,711 |
| + MF-blend | 1.95% | 31.91% | 0.029 | 1,566 |
| + Cuts (attn) | 3.36% | 35.53% | 0.038 | 2,297 |
| + Rollout (K=3) | 3.49% | 35.58% | 0.040 | 1,675 |
| + Rollout+Size (K=1) | 3.82% | 35.70% | 0.042 | 2,191 |
| Neural-Best | 1.69% | 31.73% | 0.028 | 1,509 |

**Cut-selection ablation (10 medium, seed 0):** random / highest-violation /
attention give proven-gap ratios 1.002 / 1.030 / 1.033 vs. no cuts, all
p > 0.2 — indistinguishable. **Scope:** this tests the deployed
*parameter-free* attention rule (blended with violation rank) on one root
Gomory pool. The trained Phase 5 cut head is never called by the reported
runs, so it says nothing about a learned selector or about pool quality.

**Cut-opportunity check (2026-12-09, CPU, `tools/cut_opportunity.py`,
`results/cut_opportunity/`):** root Gomory pool from the solver's own
generator, gains measured from the same root LP, share of the root gap
(SCIP reference: optimal on all 30 easy; best incumbent after 120 s on medium).
| | easy (30) | medium (15) |
|---|---|---|
| pool size (all violated at root) | ~81 | ~157 |
| best single cut | 2.27% | 0.16% |
| random single cut | 0.50% | 0.02% |
| highest violation / efficacy (single) | 1.99 / 1.96% | 0.16 / 0.16% |
| random 10 cuts | 1.57% | 0.08% |
| top-10 by violation / efficacy | 2.64 / 2.63% | 0.18 / 0.18% |
| greedy sequential 10 (expensive reference) | 2.65% | 0.18% |
| whole pool | 2.65% | 0.18% |
Conclusion: **almost no opportunity** — the whole root pool closes ~2.7% (easy)
/ ~0.2% (medium) of the gap, and top-10 by plain violation already matches
the whole pool and the greedy expert (max difference 0.17 pt). No selection
rule, learned or not, can matter on this pool. Untested: multi-round
separation, other cut families, cuts at deeper nodes.

**SCIP cut-headroom check (2026-12-09, `tools/cut_headroom_scip.py`,
`results/cut_headroom/`):** SCIP root cut loop, presolve/heuristics off,
share of root gap closed (mean / median):
| | easy (30, ref optimal) | medium (15, ref = 120 s incumbent) |
|---|---|---|
| zero-half alone | **6.84% / 4.99%** (max 25%; beats Gomory on 25/30) | ~0% (1.3 cuts applied) |
| all separators, aggressive | 6.07 / 4.72% | −0.33% |
| all separators, default | 4.88 / 3.32% | −0.38% |
| Gomory family alone | 3.11 / 2.22% | −0.42% |
| clique / odd-cycle / aggregation | 0% | 0% |
Reading: on easy instances zero-half cuts are the strongest and cheapest
family (~2.5× our current Gomory pool); on medium no separator moves the root
bound measurably (small negative values are a measurement artefact to check —
a root bound below the LP bound should be impossible). Root-gap headroom from
cuts on these random Set Cover instances is modest even for SCIP.

**Zero-half separator (2026-12-11, `bnb_wm/solver/zerohalf.py`,
`tools/zerohalf_rounds.py`, `results/zerohalf/`):** original-row zero-half
cuts, up to 10 rounds × 20 cuts, explicit LP re-solve each round; validity
tested by enumeration (`tests/test_zerohalf.py`). Share of root gap closed:
| | easy (30, optimal ref) | medium (15, incumbent ref) |
|---|---|---|
| our Gomory pool, 1 round | 2.45% | 0.18% |
| **our zero-half heuristic** | **13.15% mean / 11.96% median** (4.96–32.65%) | 0.27% |
| zero-half heuristic after Gomory | 13.37% | 0.33% |
| SCIP zero-half (earlier harness) | 6.84% | ~0% |
| exact MIP separator, 6 rounds × 5 (8 inst.) | 5.28% (121 s/inst) | — |
Easy: ours beats our Gomory pool on 30/30 and SCIP's zero-half on 29/30
(+6.3 pt), at ~1.2 s separation per instance. Medium: still tiny (few
violated odd sets found, ~14 cuts/inst; the incumbent-based gap is large).

**Zero-half end-to-end (2026-12-11, `tools/zerohalf_e2e.py`,
`results/zerohalf_e2e/`):** classical harness, PC branching, best bound. Only
the cut mode differs (zh_root = 10 rounds × 20 at the root; zh_tree = root +
1 round per node to depth 10, budget 200). All solutions verified.
| | none | Gomory | zh_root | zh_tree |
|---|---|---|---|---|
| easy (30, all solved): SGM nodes | 1,455 | 1,416 | 1,163 | **925** (p = 0.001) |
| easy: SGM time (s) | **6.3** | 8.0 | 8.0 | 11.0 (p < 1e-5) |
| medium (15, 300 s): proven gap | **17.02%** | 17.20% | 17.11% | 18.37% |
| medium: primal gap | **0.63%** | 0.75% | 0.70% | 1.51% |
| medium: separation time (s) | 0 | 0 | 5.9 | 73.5 |
Reading: zero-half cuts cut the easy tree by 36% but no fixed cut policy
wins on time at either tier (separation + larger LPs cost more than the saved
nodes; on medium the tree separator eats 73 s). A per-instance oracle choice
among none / zh_root / zh_tree would give SGM time 5.72 s vs. 6.25 s (a cut
mode is fastest on 9/30 easy instances) → modest headroom for a learned
*when/how much to cut* decision; separator speed is the other lever.

**Zero-half end-to-end with the fast separator (2026-12-11,
`separate_fast`, `results/zerohalf_e2e_fast/`):** same harness and instances.
| | none | Gomory | zh_root | zh_tree |
|---|---|---|---|---|
| easy (30, all solved): SGM nodes | 1,455 | 1,416 | 1,002 (−31%, p = 2e-4) | **895** (−38%, p = 3e-6) |
| easy: SGM time (s) | 6.3 | 8.3 | **5.9** | 8.0 |
| easy: time ratio vs none (95% CI) | 1 | 1.46 [1.18, 1.83] | **0.97 [0.81, 1.16]** (faster on 16/30) | 1.35 [1.19, 1.53] |
| medium (15, 300 s): proven gap | **16.72%** | – | 16.74% | 17.26% |
| medium: primal gap | 0.65% | – | **0.57%** | 0.97% |
| medium: SGM nodes in 300 s | 8,101 | – | 7,769 | 6,063 |
| medium: separation time (s) | 0 | – | 0.25 | 2.8 |
Reading: separation cost is gone (73.5 s → 2.8 s on medium). Root-only
zero-half is now the first cut mode that is **time-neutral while cutting easy
trees by 31%** (Gomory is 46% slower). Tree cuts still lose on time: the cost
is now the larger LPs, not separation. Medium gap is unchanged (cut-closed
root gap ~0.3% there). Note: the "none" row differs slightly from the first
run (17.02% → 16.72%) only through wall-clock timing noise at 300 s.

**Phase-4 retrain v2 (2026-12-12, lab jobs 006–008, fixed trainer, from
`highs_retrain/phase3_best.pt`; checkpoints in `checkpoints/retrain_v2/`):**
- heads (006): encoder + dynamics frozen, all 3,251 files, 15 epochs, val
  policy acc 0.352 → 0.380, 6.6 h.
- joint (007): all parameters + 0.5·L_dyn, easy + medium only (2,451 files;
  hard left out for GPU memory), batch 16, paths ≤ 8, 10 epochs, val acc
  0.347 → 0.396, 0 OOM-skipped batches, 6.4 h. Encoder moved 9.4%, dynamics 24%.
- Held-out dynamics fit (`tools/eval_dyn_alignment.py`, 300 easy+medium
  paths; rel_err = MSE(pred z', z') / MSE(z, z'), copy baseline = 1):
| checkpoint | L_dyn | z rel_err | per-var MSE (copy) | bound Huber | z spread |
|---|---|---|---|---|---|
| phase3_best (old) | 21.5 | 1.41 | 20.6 (0.16) | 0.150 | 0.103 |
| phase4_final (old, used in all results) | 19.8 | 65.3 | 16.9 (0.22) | 0.688 | 0.207 |
| heads v2 | 21.5 | 1.41 | 20.6 (0.16) | 0.150 | 0.103 |
| **joint v2** | **0.035** | **0.64** | **0.026** (0.032) | **0.003** | 0.065 |
  Hard paths (unseen by joint): joint z rel_err 11 (worse than copying),
  per-var 0.006 vs copy 0.005; old phase4_final 1,011.
  Reading: the **old per-variable dynamics was broken** (130× worse than
  copying the current embeddings — probably the split-layout conversion /
  dropped `h_cons_proj`), and the old Phase-4 encoder drift is confirmed
  (z error 65× copy). Joint v2 is the first checkpoint whose dynamics beats
  the copy baseline on held-out easy/medium paths; latents contracted (spread
  0.10 → 0.065) but did not collapse. Does not transfer to hard yet.
- Real-child check, 99 easy parent nodes (seeds 0, 2; same shortlists;
  `results/real_child/easy_retrain_v2.md`), mean regret in subtree work:
  MF 28.0, SB oracle 15.5; policy: phase3 22.8, old phase4 22.9, heads v2
  23.5, **joint v2 19.9** (best so far; vs old phase4 −3.0, CI [−8.4, 2.1],
  p = 0.20; vs MF −8.1, p = 0.001; vs SB +4.4, p = 0.74). Imagined-child
  ranking with joint v2: 26.5, worse than its own policy (+6.6, p < 0.001)
  → dynamics now fits, but the child score (r̂ + γV − w·S) is the bottleneck.
- Scoring variants (2026-12-12, same 99 nodes,
  `results/real_child/easy_scoring_variants.md`): SB-style product / min /
  sum of *predicted* child bound gains (dyn_bound head on imagined children
  minus the head on the parent) and of value-head gains on *real* children.
  None beats the policy (joint v2: imagined product 28.7, +8.8, p = 0.004;
  real-child value product 21.2, +1.2, p = 0.005). Within-node Spearman with
  the true SB product: joint policy **+0.52**; imagined bound gains −0.03
  (on 40/99 nodes all predicted gains ≤ 0, i.e. no spread at all); value
  head on real children +0.12. → The heads cannot resolve differences
  *between candidates of one node*, even given the real child LPs: they are
  trained on absolute normalised bounds, where between-node variance
  dominates. Combination rule is not the fix; **train a relative,
  within-node target** (child-minus-parent gain, ranking/listwise loss
  against SB scores, which the trajectories already store per candidate).
- Codex review (2026-12-12, `agent-bridge/archive/2026-12-12-lookahead-scoring/report.md`,
  replay `tools/lookahead_scoring.py`, `results/lookahead_scoring/easy.json`;
  regrets, tie counts and tie-break numbers re-checked here): only **3.4%** of
  normalised child-bound variance is within a parent (0.5% for raw LP bound)
  → absolute-level heads mostly learn the parent level. Floored predicted
  gains tie on 40/99 parents (policy tie-break 22.9, still > policy 19.9).
  True LP gains: product 15.5, sum 15.9 → aggregation is not the issue.
  Reward head keeps some direction signal (ρ +0.46 up, +0.24 down).
  Exploratory: the dyn_bound head on *real* child encodings, product, gave
  17.2 (< policy 19.9) — several scores tried on one sample, not established.
  Recommended fix (#1): residual correction s_i = stopgrad(policy_i) +
  f([u⁻+u⁺, |u⁻−u⁺|]) on imagined child-pair features, trained with
  within-parent listwise CE against normalised SB products (q = B/ΣB);
  #2 directional log-gain head; #3 work-weighted pairwise fine-tune;
  #4 policy fallback on ties. Open: SB-score convention in the lab data.
- CPU check of fix #1 (2026-12-12, `tools/pair_correction_check.py`,
  `results/lookahead_scoring/pair_correction.md`): linear residual on
  imagined child-pair features, listwise CE vs SB, 5 instance-grouped folds,
  99 parents. Regret vs policy 19.94: pair −1.1 [−4.1, +1.3] (λ 0.01),
  −0.2 (λ 0.1); parent-only control +0.9 / +1.2; shuffled-children control
  +1.6 / −1.05. → **No detectable child-specific signal at this size**; all
  corrections *lower* SB rank agreement (0.52 → 0.37–0.44), i.e. they
  overfit (516 features, ~79 training parents). Needs the lab trajectories
  (thousands of nodes with per-candidate SB scores) to decide.

**v3 retrain on product-SB labels (lab jobs 009c, 012–016, 2026-12-24):**
data: 800 easy × ≤150 + 120 medium × 100 expanded nodes (920 files), labels
verified (winner fractionality 0.38 / 0.35, ρ(SB, frac) +0.68 / +0.86, no
winner below 0.1). Phase 1 val acc 0.309 (all fractional candidates); Phase 2
value Spearman 0.655; Phase 3 one-step latent MSE 0.0037, bound MAE 0.076
(depth 8: 0.016 / 0.177). (Jobs 012/013 report exit 2 only from a final `ls`
of not-yet-existing subfolders; training completed.)
**Fresh-node evaluation (job 016, `results/jobs/016-v3-eval/sb_eval/`, same
cached nodes as the Codex ablation suite), SB loss (lower better):**
| | easy (293 nodes) | medium (80 nodes) |
|---|---|---|
| random | 0.809 | 0.825 |
| genuine MF | 0.661 | 0.576 |
| old checkpoint (retrain_v2 joint) | 0.952 | 0.971 |
| **v3 policy** | **0.159** | **0.094** |
acc@1 0.45 / 0.55 (MF 0.05), acc@5 0.90 / 0.95, Spearman 0.92 / 0.95;
v3 − MF significant on every metric (Holm p ≤ 0.0008). **The label fix
works: first policy that ranks like strong branching.**
Dynamics ablation (014 vs 015): Phase 4 did not improve the policy in either
arm (val acc fell after epoch 1 → best = epoch 1 ≈ Phase 1); joint, no-dyn and
Phase 1 are indistinguishable → no evidence for or against L_dyn as a policy
auxiliary on v3. **Solver-level easy benchmark with the v3 policy (2026-12-24, group
`branching`, 30 instances, 300 s, CPU, `results/v3_branching/`):** every run
optimal, all 210 solutions feasible, all objectives equal to PC-0's.
| row | SGM nodes | SGM time | time ratio vs PC-0 [95% CI] | faster than PC-0 |
|---|---|---|---|---|
| genuine MF | 1,868 | 9.9 s | 1.30 [1.16, 1.46] | 7/30 |
| PC-0 | 1,455 | 7.4 s | 1 | – |
| SB-4 | 607 | 7.9 s | 1.06 [0.87, 1.29] | 14/30 |
| v3 policy (every node) | **279** | 6.3 s | 0.87 [0.75, 1.00] | 16/30 |
| hybrid d ≤ 0 | 1,124 | 5.9 s | 0.82 [0.72, 0.93] | 21/30 |
| **hybrid d ≤ 3** | 493 | **3.1 s** | **0.49 [0.41, 0.58]** | **27/30** (p = 3e-8) |
| hybrid d ≤ 6 | 343 | 3.6 s | 0.55 [0.45, 0.68] | 24/30 |
**First clear positive result:** the v3 policy builds 5× smaller trees than
PC-0 (2× smaller than SB-4), and the hybrid (neural branching in the top 4
levels, PC-0 below) proves optimality **2× faster than PC-0** on easy. Model
time with d ≤ 3: 0.3 s per instance. CPU inference; medium on GPU next.

**Fresh-seed replication (seeds 50–52, never used before; 30 easy, CPU,
`results/v3_branching/easy_fresh*`):** all optimal, 0 infeasible, objectives
equal. Hybrid d ≤ 3: SGM time 3.5 s vs PC-0 8.4 s, **ratio 0.48 [0.41,
0.55], faster on 29/30 (p = 9e-9)**; d ≤ 6 0.56 (27/30); policy alone 0.90
(n.s.); SB-4 1.06; genuine MF 1.36. **The 2× result replicates.**

**Solver-level medium benchmark with the v3 policy (lab job 017, GPU,
15 instances, 300 s; parsed from the job log, `results/v3_branching/medium_summary.md`):**
no method closes an instance; equal-time proven gap:
| row | SGM nodes | primal gap | proven gap | better than PC-0 | p |
|---|---|---|---|---|---|
| genuine MF | 6,988 | 1.60% | 17.55% | 4/15 | 0.06 |
| PC-0 | 6,599 | 1.15% | 17.07% | – | – |
| SB-4 | 3,978 | 1.23% | 16.73% | 10/15 | 0.42 |
| **v3 policy** | 4,015 | 1.37% | **15.55%** | **15/15** | **6e-5** |
| hybrid d ≤ 3 | 6,716 | 1.13% | 15.99% | 13/15 | 0.02 |
| **hybrid d ≤ 6** | 7,544 | 1.32% | **15.29%** | **14/15** | **2e-4** |
Both the standalone v3 policy and hybrid d ≤ 6 raised the dual lower bound
relative to PC-0 on 15/15 matched instance hashes. The standalone policy
narrowed the proven gap on 15/15 and d ≤ 6 on 14/15. This distinction
matters because the incumbent also enters the gap. (Verified against the restored JSONL: 105 records, 0 infeasible, identical proven gaps. The JSONL was first dropped by the runner's
conflict recovery, which re-applied only `results/jobs/<job>/`; recovery job
017c restores it from `runner-backup/017-v3-branching-medium`; runner fixed to
re-apply every changed file under `results/`.)

**Imagined diving test (2026-12-24, `tools/imagined_dive.py`,
`results/imagined_dive/`, CPU):** learned dive = frozen v3 embeddings + a
ranking head trained to put columns that are 1 in a SCIP solution first
(1,940 train / 467 val states from 50 easy + 30 medium instances; val top-1
in solution 0.75 vs 0.33 random). Every variant solves the real LP after each
fixing; same exact repair. Gap to SCIP (easy optimal, medium 120 s incumbent):
| dive | easy gap / time | medium gap / time |
|---|---|---|
| LP dive k = 1 (no model) | 2.78% / 0.07 s | **1.69%** / 0.39 s |
| learned, root embeddings only | 4.20% / 0.10 s | 5.94% / 0.68 s |
| learned, **imagined** embeddings (dynamics) | **11.38%** / 0.24 s | **17.16%** / 1.08 s |
| learned, re-encoded every step | **1.69%** / 0.76 s | 5.09% / 11.2 s |
Reading: (1) **the current dynamics model makes the dive much worse** —
imagined embeddings are worse than not updating at all (+7.2 pt easy,
+11.2 pt medium vs root-only, p ≤ 2e-6). It was trained on short branching
paths (≤ 16, mixed directions on SB-chosen columns); 20–40 consecutive
fixings to 1 are far outside that distribution. (2) A learned dive with real
embeddings **beats LP diving on easy** (1.69% vs 2.78%, p = 0.03) but is 11×
slower and loses on medium (head trained on only 30 medium instances). Not a
deployable result; dynamics needs dive-transition training before any
diving claim.

**Dynamics diagnostics (2026-12-24, `results/imagined_dive/horizon_*`,
`*_reencode.*`):** (a) horizon — along the same learned dive, imagined (from
the root) vs re-encoded state after t fixings; rel = MSE(imagined, real) /
MSE(root copy, real):
| t | easy z rel / h rel | easy ρ imag vs ρ root | medium z rel / h rel | medium ρ imag vs ρ root |
|---|---|---|---|---|
| 1 | 0.93 / 1.05 | 0.950 / 0.959 | 0.26 / 0.74 | 0.954 / 0.957 |
| 4 | 0.42 / 1.19 | 0.851 / 0.885 | 0.20 / 0.62 | 0.899 / 0.911 |
| 16 | 0.14 / 1.25 | 0.322 / 0.577 | 0.17 / 0.79 | 0.531 / 0.752 |
(ρ = Spearman of head scores with the real state's.) The **global latent is
predicted well** (beats copying, improving with depth), but the
**per-variable embeddings that drive the ranking do not** (worse than copying
on easy, only modestly better on medium), and ranking agreement is below the
no-update copy at every measured horizon. Disagreement starts at step 1.
This comparison cannot isolate its cause or exclude additional drift.
(b) periodic re-encoding — gap to SCIP (encodes per dive):
| dive | easy | medium |
|---|---|---|
| LP dive k = 1 | 2.78% (0) | **1.69%** (0) |
| root only / imagined only | 4.20% / 11.38% (1) | 5.94% / 17.16% (1) |
| imagine, re-encode every 8 / 4 | 4.07% (3.6) / 3.11% (6.2) | 7.59% / 4.51% |
| **imagine 1 step, re-encode every 2** | **1.52%** (10.6) | 4.30% (18.9) |
| re-encode every step | 1.69% (21.6) | 5.09% (39.7) |
On easy, alternating real and imagined states uses **half the encoder calls**.
The paired gap difference vs full re-encoding is −0.17 points (95% bootstrap
interval −0.78 to +0.45). Its gap is lower than LP diving (−1.25 points,
p = 0.006). All medium learned dives trail LP diving. Learned dives remain
slower on CPU. See the matched copy control below for the incremental effect of imagination.

**[Conditional label audit](research/optimality-audit.md) (2026-12-24).**
Replaying collection on easy seeds 0, 2, 3 gave 391/744 retained states with
a fixing outside the reference. At one selected late state per eligible
instance, 21/25 showed a strict reversal of membership vs permanent-fixing
quality. This is a witness search on evaluation instances. Training prevalence
is unknown. On small problems, optimal permanent fixings and the best
LP continuation with unrestricted repair had disjoint best sets in 9/150 states.

**Dynamics-as-auxiliary, arm 1 (lab job 018, from scratch, policy +
value/size/ctg/integrality + 0.5·L_dyn, 15 epochs):** val policy acc 0.311
(rising to the last epoch). Arm 2 (019, no L_dyn) and the fresh-node
evaluation (020) pending. Job 017b (old collector) was stopped; its output is
discarded.

**Dynamics ablation, step 3 — learned child values: real vs imagined children
(2026-12-26, `tools/child_value.py`, `results/child_value/`, data
`checkpoints/child_{medium,easy}.npz`):** 2,128 medium / 1,959 easy states
(training seeds; roll-in 60% head, 40% uniform in shortlist), head's top-4
children each with completion cost and four views; same MLP + pairwise
ranking per view, 3 seeds, held-out instances; whole dives on the ceiling
test's 30 medium + 30 easy instances.
| view | val regret medium | easy | dive vs head medium std | medium fresh | easy |
|---|---|---|---|---|---|
| parent (no lookahead) | 1.26% | 1.38% | +0.94% | −0.36% | −0.23% |
| real child (LP + encode per child) | 1.12% | 1.35% | +0.70% | −0.25% | −0.45% |
| imagined child (dynamics) | 1.19% | 1.26% | +1.28% (p = 0.04, worse) | −0.49% | +0.03% |
| capacity control | 1.24% | 1.31% | +0.75% | −0.36% | −0.08% |
| random (val) | 1.21% | 1.37% | | | |
Offline: real − parent −0.12 pt medium (p = 0.01); imag − parent −0.12 pt
easy (22/25, p = 0.001); everything else n.s.; all views ≈ random. In whole
dives no view beats the plain head (all n.s. except imag worse on medium std).
Real-child rule costs 61–64 s per medium dive (10× head).
→ **The tested value models could not extract the completion signal behind
the ceiling test's gain — not even from real child encodings.** This does
not prove the information is absent (encoder, head capacity, objective,
continuation sensitivity and data size are not isolated), and the oracle is
the best choice under one continuation heuristic, not an upper bound on all
lookahead.

**Track B pilot — value of exact lookahead at shallow nodes (2026-12-27,
`results/trackb_pilot/easy_dev.jsonl`, group `trackb`):** 20 fresh easy
dev instances (seeds 750000–750019), hybrid d ≤ 3, v3 top-5 reranked at every
node of depth ≤ 3 (probes isolated, time-budgeted). All arms optimal with
identical objectives; 0 unresolved probes, 0 fallbacks.
| arm | SGM nodes | ratio vs v3 [95% CI] | b/w | decisions changed | spec LPs | time (excl. rerank) |
|---|---|---|---|---|---|---|
| v3 hybrid | 424 | 1 | – | – | 0 | 2.71 s |
| exact SB top-5 (product) | 430 | 1.01 [0.94, 1.10] | 8/12 | 190/291 | 146 | 3.80 (2.72) s |
| B-min (one-step min frontier) | 427 | 1.01 [0.94, 1.08] | 10/8 | 193/298 | 149 | 3.94 (2.86) s |
| tableau estimate | 467 | 1.10 [1.00, 1.22] | 6/14 | 238/294 | 0 | 2.99 (2.93) s |
| exact two-step | 427 | 1.01 [0.94, 1.07] | 11/9 | 207/300 | 448 | 6.21 (3.02) s |
| two-step + 1 discrepancy | 424 | 1.00 [0.93, 1.08] | 12/8 | 200/300 | 582 | 6.76 (2.80) s |
| two-step + random alternative | 423 | 1.00 [0.93, 1.07] | 10/10 | 213/300 | 587 | 6.67 (2.79) s |
Pairwise (nodes): B-min vs SB 0.995 (p = 0.48); tableau vs SB 1.08 (p = 0.49);
two-step vs B-min 0.998 (p = 0.72); discrepancy vs two-step 0.994 (p = 0.25);
discrepancy vs random 1.001 (p = 0.32). Discrepancy skip saved 168 of 1,500
alternative evaluations.
→ **Clean null on easy: exact lookahead changes 65–80% of the shallow
decisions but not the tree size** (no arm near the 5% screen; CIs mostly
exclude ≥ 7% savings). Among v3's top 5, the shallow choice barely matters
for proof effort here. Easy trees are small (~424 nodes, ≤ 15 reranked
decisions per instance), so the decisive test is medium, where the bound at
fixed effort is the target.

**Track B medium pilot — fixed node budget (2026-12-27,
`results/trackb_pilot/medium_dev.jsonl`, pre-registration
`medium_preregistration.md`, analysis `medium_analysis.txt`,
`tools/trackb_analyze.py`):** 20 fresh medium dev seeds 750000–750019,
hybrid d ≤ 6, 2,000 nodes, no dives/cuts, identical root incumbent and root
bound in every arm (checked); 0 unresolved probes, 0 fallbacks. Primary =
LB after 2,000 nodes paired vs v3 (screen: ≥ 5% extra closure, CI excl. 0).
| arm | extra closure vs v3 [95% CI] | W/L | p | LB@100 W/L | AUC W/L | decisions changed | spec LPs / inst | wall |
|---|---|---|---|---|---|---|---|---|
| v3 hybrid | – | – | – | – | – | – | 0 | 105 s |
| random top-5 (2 seeds, mean) | −2.7% [−3.2, −2.2] | 0/20 | <0.001 | 1/19 | 0/20 | 84% | 0 | 106 s |
| exact SB product | +0.06% [−0.4, +0.6] | 10/10 | 0.78 | 16/4 (p=0.001) | 14/6 (p=0.04) | 58% | 1,214 | 168 s |
| B-min | −2.3% [−2.9, −1.7] | 2/18 | <0.001 | 12/8 | 2/18 | 75% | 1,267 | 174 s |
| exact two-step | −1.9% [−2.5, −1.4] | 1/19 | <0.001 | 10/10 | 1/19 | 75% | 3,795 | 303 s |
| two-step + 1 discrepancy | −2.0% [−2.4, −1.6] | 0/20 | <0.001 | 10/10 | 0/20 | 76% | 5,021 | 405 s |
| two-step **product** (exploratory, added 2026-12-28) | −0.34% [−0.9, +0.4] | 5/15 | 0.08 | 5/15 | 9/11 | 68% | 3,468 | 268 s |
→ **No arm passes the screen. Unlike easy, medium is not flat:** v3's
ranking matters (random top-5 loses on 20/20), v3 ≈ its teacher (exact SB)
at 2,000 nodes (SB only leads early, fading by 1,000 nodes), and **deeper
exact lookahead on child bounds (B-min, two-step, discrepancy) is worse than
one-step SB/v3** from 250 nodes on. So better prediction of future child
bounds — the current dynamics target — has no headroom here; per the agreed
plan, the next step is to revisit the world-model target (subtree work,
global tree dynamics, cut interventions). Wall times inflated by
state-cleared probes (~50 ms vs ~7 ms warm). **Two-step product follow-up (exploratory):** vs two-step min +1.55%
[+1.0, +2.1], 16/4, p = 1e-4; vs one-step SB −0.40% [−0.9, +0.1], 8/12,
p = 0.19. → The two-step loss came from the min aggregation; with the product
rule a second step adds nothing over one-step SB (and SB ≈ v3). No evidence
that deeper LP-bound lookahead helps here. (Spec-LP column corrected
2026-12-28; first version was divided by 20 twice — caught by Codex.)

**Hard tier vs SCIP (Track A, 2026-12-27, `results/v3_hard/hard.jsonl`):**
1000×2000, 600 s, 15 instances (seeds 0/2/3 × 5), cloud CPU, 4 workers, all
rows in one batch (one crashed job — caused by editing solver code mid-run —
removed and rerun). Primal gap vs best row.
| row | primal | proven | LB | PI | nodes |
|---|---|---|---|---|---|
| PC-0 | 2.14% | 31.33% | 46.58 | 0.029 | 3,085 |
| hybrid d≤6 | 2.75% | 31.06% | 47.05 | 0.043 | 2,354 |
| **hybrid d≤6 + periodic LP dives** | **0.32%** | **29.42%** | 47.02 | **0.005** | 2,263 |
| SCIP default | 4.27% | 34.33% | 45.47 | 0.069 | 1,332 |
- **hybrid + periodic LP dives vs SCIP: primal, proven gap, primal integral
  and lower bound all better on 15/15 (p = 6e-5 each).**
- vs PC-0: primal 14/15 (p = 0.008), proven gap 14/15 (p = 0.003), PI
  14/15, LB 15/15.
- plain hybrid vs SCIP: proven gap and LB 15/15, PI 14/15, primal 11/15
  (p = 0.015); vs PC-0: LB 15/15 but PI worse (1/14) — the dives supply the
  incumbents. All incumbents feasible; nobody closes an instance.
(SCIP PI uses the corrected trace.)

**HiGHS state carry-over and transition ambiguity (2026-12-27):** while
building the Track B pilot, speculative LP probes on the main HiGHS object
changed the search even with unchanged branching decisions (39 vs 31 and 51
vs 53 nodes on two 100×200 instances): HiGHS keeps internal state between
runs, so later node LPs land on different, equally optimal vertices. Fixed
for the pilot (probes on a separate instance, `clearSolver()` before each;
`tests/test_shallow_rerank.py::test_probes_do_not_change_the_search`).
**Implication (open hypothesis, not a conclusion):** all dynamics training
transitions were collected on one HiGHS object with solve history, so
vertex-dependent targets (x*, duals, fractional set, next embedding) may be
partly history-dependent, while objective values are not. Possible
contributor to the dynamics failures; motivates value-/decision-equivalent
targets. **Queued diagnostic (after the hard run and pilot):** same parent +
same intervention, children solved under different valid initialisations /
histories; measure objective variation, fractional-set Jaccard, primal/dual
differences, embedding differences, policy and SB agreement on the child.

**Transition-ambiguity diagnostic — done (2026-12-28,
`tools/ambiguity_check.py`, `results/ambiguity/{easy,medium}.json`):**
10 easy + 10 medium dev instances (seeds 750000–750009), 10 parents each from
v3 dives (depth 0–6, one persistent HiGHS object), both children of v3's
top-1 → 200 interventions per tier. Each child solved 8 ways: main persistent
object (collection-like), fresh cold, fresh warm (parent basis), alternative
history (root → parent's sibling → parent), after 5 other probes; plus
primal simplex, another random seed, IPM + crossover.
| | easy | medium |
|---|---|---|
| child objective / primal x identical (all 28 pairs) | 100% | 100% |
| fractional-set Jaccard | 1.00 | 1.00 |
| basis-status entries differing | 0.3% | 0.005% |
| duals y, rel. L2 (history pairs) | 5.8% | 0.18% |
| global z, rel. L2 | 1.5% | 0.04% |
| candidate h_vars, rel. L2 | 1.2% | 0.04% |
| policy top-1 differs (any history pair) | 4.5% of interventions | 0.5% |
| SB winner in policy top-5 differs | 0.5% | 0% |
→ **Hypothesis largely refuted:** the child's LP optimum is unique; history
only picks among dual solutions (primal degeneracy), giving small embedding
shifts (tiny on medium) and rare decision flips, mostly near-ties. Not a
plausible explanation for the dynamics failures; irreducible target noise is
negligible for z and h. (The earlier 39 vs 31 node divergence is consistent
with rare near-tie flips cascading through the tree.) Caveat: parents at
depth ≤ 6 only.

**Alternative world-model targets (Codex, 2026-12-28, archived in
`agent-bridge/archive/2026-12-28-wm-targets/`):** ranks (1) action-conditioned
frontier evolution / work to reach a bound threshold, (2) marginal value of a
policy call vs PC-0, (3) delayed cut-batch response, (4) invariant
observations (largely settled by the ambiguity diagnostic). Verified: its
trace script reproduces exactly. Exploratory, post hoc (thresholds chosen
after seeing the data): exact SB reaches 10/15/20% of the initial gap in
0.887/0.875/0.910× v3's nodes (20%: earlier on 14, later on 2), at 2.2–2.5×
recorded time; two-step/B-min/LDS need 1.04–1.07× v3, random top-5
1.19–1.24×. Key structural point: with no pruning, the frontier-count update
after an expansion is identical for every branching variable — action
effects appear only through the solved child bounds. Citations not checked
(arXiv unreachable from the cloud). Proposed CPU test 1 (force v3 rank 1/2/5
at the root, 128 nodes, replay early winner to 500) under review.

**CPU test 1 — persistence of one early branching intervention (2026-12-28,
`tools/root_intervention.py`, `tools/root_intervention_analyze.py`,
`results/root_intervention/medium{.jsonl,_analysis.txt}`):** 10 fresh medium
dev instances (750030–750039, hash-disjoint from all recorded runs), hybrid
d ≤ 6, 2,000 nodes, per-node logs. Arms: A v3; B/C v3 rank 2/5 at root; D exact
SB winner at root (all fractional); E/F v3 rank 2/5 at the first depth-6 node
(processed at node 12–32). Replay exact (D ≡ A where SB = v3; E/F ≡ A up to
the intervention). All arms reach 20% of the initial gap.
- **Screen failed.** Root-best (selected at 128 nodes) vs deep-best: work to
  20% ratio 1.02 (2/4), LB@500 −0.11 pp (1/5). With selection by LB@128 for
  both: 0.998 (6/3), LB@500 −0.15 pp (2/7). Work 10%→20% ratio 1.00–1.03.
- **Single arms vs v3:** B 1.03, C 1.06 (LB@500 1/9), D (exact SB root) 1.03,
  E 1.00, F 1.00; no alternative root action beats v3's.
- **No persistence:** Spearman(LB@128, LB@500) +0.15 root / −0.29 deep; the
  early winner is not the 2,000-node winner on 90% (root) / 70% (deep) of
  instances. Root actions spread the bound more than deep ones (0.25 vs 0.12
  pp of initial gap at 2,000 nodes), but the effect is small and not
  predictable from early progress.
- **Selection-timing bias (supplementary):** 10% was reached before the deep
  intervention on 4/10; deep early keys tied on 9/10 (children of the forced
  node are expanded later under best-bound order), so the original deep
  portfolio was effectively v3 — hence the LB@128 re-selection, with the same
  conclusion.
→ **One isolated branching action does not produce a persistent,
early-detectable change in computational work on medium.** Per the agreed
decision table: move to interventions with larger effect — sequences /
policies of decisions, or cut interventions.

**Cut-intervention smoke test (2026-12-28, `tools/cut_smoke.py`,
`results/cut_smoke/{medium,hard}.json`):** root pools on the test-1 medium
instances (750030–750039; reference = 2,000-node v3 run) and 3 hard.
| medium, mean of 10 | % of (U − L0) | % of 2,000-node branching progress |
|---|---|---|
| Gomory, all 50 (all violated) | 0.13% | 0.38% |
| zero-half, all (~12 cuts) | 0.30% | 0.90% |
| zero-half top-8 by efficacy | 0.28% | 0.85% |
| Gomory + zero-half | 0.33% | 0.99% |
| zero-half, 10 rounds (~17 cuts) | 0.40% (max 0.76%) | 1.16% (max 2.4%) |
Gomory cuts are 99.9% dense and near-duplicates (median max cosine 0.97);
top-8 = all 50. Hard: **no** violated zero-half cuts at the root; Gomory lift
≈ 0.005 absolute. No cut invalid at the reference incumbent. → On medium/hard
the entire available pool moves the bound by ~1% of what 2,000 nodes of
branching do; differences *between* selection rules are smaller still
(≤ 0.2% of the gap). The planned 7-arm cut pilot has no measurable headroom
with these separators on these tiers (matches the 2026-12-09/11 findings);
easy is the only tier where cuts matter (13% root gap, −31% nodes).

**CPU test 2 — macro-action headroom (2026-12-28/29, `tools/macro_action.py`,
`results/macro_action/{medium.jsonl,medium_analysis.txt,medium_preregistration.md}`):**
10 fresh medium (750040–750049), 1,000 nodes. Strategies P0 = PC-0, P1/P2 =
hybrid d3/d6 (P2 = base), P3 = v3 every depth, P4 = SB over v3 top-5 every
depth, P5a/b = random top-5 every depth. Single switches from P2 in windows
0+64, 0+256, 128+128, 500+256 (40 segments). Behaviour verified distinct:
below depth 6, P3/P4/P5 differ from PC-0 on ~90% of decisions (P0 = P1 = P2
there). **Pre-registered screen FAILED** (1, 3, 4 fail; 2 passes):
1. structured best-of-3 {P2,P0,P3} work ratio 0.967 vs perturbation {P2,P5a,P5b}
   0.989 (17/16, p = 0.11; needs ≤ 0.95 and p < 0.05).
2. winner's LB@1000 vs base +0.25 pp ✓.
3. segment winners (all 7): P4 24, P5a 7, P5b 6, P2 2, P3 1 — "stronger is
   better", not state-dependent.
4. matched wall −1.63 pp (CPU encoder cost).
Fixed whole-run, LB@1000 as % of initial gap (wall): P0 20.8 (44 s), P1 24.3
(49 s), P2 25.7 (87 s), **P3 26.9** (411 s), P5a 25.7 (412 s); extra
(outside pre-reg) P4 27.4 (838 s). **Instance-best fixed = global best (P3
wins every instance) → zero instance headroom.** Best single switch per
segment 26.2 < fixed P3 26.9 → adaptive switching does not beat the
strongest fixed strategy. Ordering is monotone in policy strength
P0 < P1 < P2 < P3 < P4 at matched nodes and at matched LP iterations (at P2's
iterations: P3 +1.04 pp, P4 +1.50 pp); P3 − P2 = +0.97…+1.48 pp 10/10;
P3 − random top-5 +0.75…+1.86 pp 10/10 → v3's ranking carries signal below
depth 6 too; P4 − P3 +0.26…+0.90 10/10 (p = 0.002). At matched wall time
P2 is best (P3 20.2, P4 17.4); encoder = 89% of P3's wall on CPU
(~0.36 s/call). **Reading:** no switching headroom; the depth-6 cutoff is a
CPU-cost compromise, not a quality optimum. Multi-switch trajectories not run
(gated on this screen). Open: whether cheaper deep inference (GPU timing, or
`_VarDynamics`-predicted `h_vars` instead of re-encoding) makes P3 pay off
in wall time.

**CPU test 3 — latent propagation, Phase A offline (2026-12-29,
`tools/latent_prop_offline.py`, `tools/latent_prop_supp.py`, analyses
`results/latent_prop/{offline,supp}_medium_analysis.txt`, pre-registration
`results/latent_prop/preregistration.md`):** medium 750051–750060, full-v3
trajectory, 1,000 nodes; 8,830 nodes at depth ≥ 7, exact product SB on all
candidates at 880. v3 joint checkpoint (its dynamics trained on true
parent→child paths, job 013). Policy head and `_VarDynamics` are per row →
lazy candidate-row propagation is exact (checked). References: SB regret fresh
v3 0.152, PC-0 0.485. Share of the PC-0→fresh regret gap recovered at
ancestral distance k = 1/2/4/8: copy 47/25/5/−12%, dyn 49/29/7/−13%, matched
noise 41/18/2/−17%. Top-1 agreement at k = 4: copy 8.3%, dyn 7.0% (dyn < copy
9/10). **Gate A FAILED** (1, 3, 4 fail). Phase B not run.
Supplementary (outside the gate): (1) real h + predicted z ≈ fresh (top-1
98%, SB regret 0.150–0.152 at every k) while predicted h + real z ≈ dyn → the
error is entirely in the per-variable embeddings; z dynamics is fine.
(2) Not a near-tie effect: copy/dyn SB regret 0.29–0.36 (k = 1) in every
fresh-margin quartile, also the highest. (3) Not depth shift: k = 1 agreement
copy/dyn 0.28/0.19 at depth 1–3 (trained region) vs 0.23/0.20 at 7–10; dyn is
below copy at every depth. (4) Centred logit error predicts disagreement
slightly better than h MSE / cosine (AUC 0.695 vs 0.644/0.645). (5) Cost on
the real trees (Phase A timings, 4-worker load; extra ms/node over the
hybrid): refresh-2 +126, -4 +59, -8 +22, -16 / anchor at depth 6 +9,
incremental full-V step +5; budget ≈ 21–24 ms for full recovery. Only
refresh-≥8 is affordable and recovers nothing. **Reading:** a single
branching step changes the child's ranking a lot (copying the parent agrees
22%), and the current dynamics does not predict that change. The missing
information is the child's new LP solution, which the solver has for free →
next candidate is an observation-corrected variable update (frozen v3
encoder/policy, matched copy+observation control). Not authorised yet.

**Codex review (2026-12-29, archived `agent-bridge/archive/2026-12-29-latent-correction-review/`):**
11 primary sources (value equivalence, policy distillation, RKN, RIPPLE++,
SPR, MuZero, Gupta et al. 2020 hybrid branching, Lookback, PlanB&B). Cached
GNN context + current LP features + distillation (Gupta 2020) and latent B&B
dynamics (PlanB&B) are prior art; candidate novelty is only recursive
action-conditioned propagation corrected by exact child LP observations,
beating equally informed cached/recurrent baselines at deployable cost.
Verified here: perfect copy/dyn selector bound 68.5/54.2/36.3/22.4% at
k = 1/2/4/8 (reproduced exactly).

**CPU test 4 step 1 — one-step observation correction (2026-12-29,
`tools/latent_corr_{collect,fit,analyze}.py`, `results/latent_corr/{preregistration.md,step1.json,step1_analysis.txt,manifest.jsonl}`,
data `checkpoints/latent_corr/` 7.8 GB, gitignored):** full-v3 trajectories,
1,000 nodes; fit 1300–1308 (8,991 nodes), val 1309–1311, dev 750051–750060
(8,830 deep nodes; Phase A SB probes joined, 880 nodes, 0 mismatches;
uncorrected refs reproduce Phase A exactly). Frozen encoder/dynamics/policy;
row-wise residual G(prior, child LP inputs, change vs parent, action,
direction, Δobj), 3 seeds. Dev SB regret (recovery of PC-0 0.485 → fresh
0.151 gap) / top-1 agreement at depth ≥ 7:
| arm | SB regret | recovery | top-1 |
|---|---|---|---|
| copy / dyn uncorrected | 0.328 / 0.320 | 47 / 49% | 0.22 / 0.18 |
| copy + G (recon / KL) | 0.187 / 0.182 | 89 / 91% | 0.62 / 0.63 |
| dyn + G (recon / KL) | 0.191 / 0.180 | 88 / 91% | 0.59 / 0.63 |
| LP-features-only scorer | 0.265 | 66% | 0.35 |
| cached parent row + z + LP direct scorer | 0.182 | 91% | 0.63 |
Head 0.1–0.3 ms/node; seeds agree within 0.01. Predicted z instead of parent
z changes nothing. **Screen FAILED on criterion 2 only** (dyn+G vs copy+G:
+0.002 regret, 7/10); 1, 3, 4 pass. **Reading:** the child's exact LP
observations + cached parent embeddings recover ~90% of v3's decision
quality at one step for < 0.3 ms; embeddings matter (LP-only 66%); the
dynamics prior adds nothing → per pre-registration the gain is attributed
to observation/context reuse (Gupta-style), not the world model. One step
= parent freshly encoded (refresh-2, +126 ms/node), so not deployable as
is; open: does a fixed anchor (e.g. depth-6 embeddings) + current LP
features hold up at k = 4/8 and in the solver.

**CPU test 4 step 2, Stage A — one-step heads applied over k steps
(2026-12-29, `tools/latent_corr_multistep{,_analyze}.py`,
`results/latent_corr/{multistep_preregistration.md,step2_stageA.json,step2_stageA_analysis.txt}`,
heads `checkpoints/latent_corr/heads_step2.pt`):** same dev nodes; only the
anchor's real (h, z, tokens) used, every later state is the arm's own.
Recovery of the PC-0→fresh SB-regret gap (%), k = 1/2/4/8/16/depth-6 anchor:
| arm | 1 | 2 | 4 | 8 | 16 | a6 |
|---|---|---|---|---|---|---|
| copy / dyn uncorrected | 47/49 | 25/28 | 5/7 | −12/−9 | −15/−70 | 7/10 |
| A fixed anchor direct scorer | 91 | 70 | 53 | 37 | 4 | 56 |
| E fixed anchor + G | 91 | 56 | 33 | 15 | −9 | 37 |
| B recursive copy + G | 91 | 12 | 14 | −46 | −55 | 8 |
| C recursive dyn + G | 92 | **88** | −15 | −14 | −12 | 13 |
| D recursive new transition + G | 91 | 11 | 12 | −59 | −88 | −15 |
**Screen FAILED** (C 8-step −14%, anchor 13%; A best at every k ≥ 4).
**Caveat (audit, same day): B/C/D at k ≥ 2 are contaminated by a scaling
bug** — heads were fitted on fractional rows only (9 of 21 inputs constant,
sd ≈ 1e-6); integral rows in rollouts get inputs of ±1e6 (residual ≈ 3·10⁴
vs ‖h‖ ≈ 8). A and E are valid. Fixed in Stage B.
B and D diverge when fed their own outputs (h MSE 10⁶–10⁹: one-step
residuals compound); C stays bounded (dynamics' LayerNorm; h MSE 0.06→0.19)
and is the best arm at k = 2 (88% vs A 70%, post hoc) but collapses by k = 4.
Cost (single thread, candidate + path rows): B 0.35, D 0.66, C 2.5 ms/step.
Reading: one-step-trained correctors are not stable under recursion; the
fixed-anchor direct scorer (Gupta-style) degrades most gracefully. Next
(proposed, not run): Stage B unrolled training with corrected states fed
forward, LayerNorm on every recursive arm (so C's stability is not just
normalisation), A and E retrained on anchor distances 1–8.

**CPU test 4 step 2, Stage B — unrolled multi-step training (2026-12-29,
`tools/latent_corr_stageB{,_analyze}.py`, `results/latent_corr/{stageB_dev.json,stageB_dev_analysis.txt}`,
spec in the pre-registration addendum, heads `checkpoints/latent_corr/stageB_heads/`):**
scaling bug fixed (all rollout rows in training, standardisation over them);
1,620 fit / 360 val 8-step paths; curriculum 1-2-4-8; KL primary + 0.1·recon
(chosen on val for every arm); LayerNorm on every non-A arm; new arm R =
frozen random-init dynamics + G. Dev recovery (%), 3 seeds (seed spread ≤ 3 pp
except k = 16):
| arm | 1 | 2 | 4 | 8 | 16* | a6 | ms/step |
|---|---|---|---|---|---|---|---|
| A fixed anchor direct scorer | 88 | 88 | 86 | 82 | 61 | 86 | 0.25 |
| E fixed anchor + G | 88 | 88 | 85 | 80 | 65 | 86 | 0.55 |
| B recursive copy + G | 90 | 88 | 85 | 82 | 71 | 87 | 0.55 |
| C pretrained dynamics + G | 87 | 87 | 85 | 83 | 77 | 86 | 2.9 |
| R random dynamics + G | 88 | 86 | 84 | 82 | 65 | 86 | 2.9 |
| D new transition + G | 90 | 89 | 86 | 83 | 75 | 88 | 0.85 |
*k = 16: 30 targets/instance, extrapolation only. Top-1 agreement at k = 8
≈ 0.47–0.51 for all arms; states bounded (‖h‖ 8–10).
**Screen FAILED on attribution:** C meets the recovery thresholds (83% at
k = 8 ≥ 70; 86% from the depth-6 anchor ≥ 60) and cost, but C − B = +0.9 pp
(k = 8) / −0.6 pp (a6), and C beats the best alternative (D) on 3/10 / 4/10
and R on 5/10. **Reading:** multi-step training fixes the degradation — all
arms recover 80–83% at 8 steps and 86–88% from the depth-6 anchor — but
pretrained dynamics adds nothing over copying, a new transition, random
dynamics or a static anchor scorer. The cheapest arm (A: depth-6 cached
embeddings + current LP features, 0.25 ms/node, no recursion, no state per
open node) is as good as any. Offline per-decision recovery; the solver-level
effect (bound at equal wall time) is untested. Only hint for dynamics: k = 16
(C 77 vs B 71 vs A 61), too few nodes to rely on.
Confound: Stage B introduced the scaling fix, LayerNorm and multi-step
training together, so their individual contributions to the Stage A → B
improvement are not established.

**Horizon / staleness diagnostic (exploratory, 2026-12-29,
`tools/latent_corr_horizon{,_analyze}.py`, `results/latent_corr/horizon_dev{.json,_analysis.txt}`):**
Stage B heads, 3 seeds, dev trajectories. (1) 309 matched targets with an
ancestor at distance 16 (2–90 per instance; only 33 SB-probed → teacher
agreement used): top-1 agreement k = 8 → 16: A 0.535 → 0.477, B 0.546 →
0.487, C 0.539 → 0.504, D 0.539 → 0.508, R 0.501 → 0.416. At k = 16: C − B
+0.001 (6/3 instances), C − A +0.036 (6/3), C − R +0.047 (8/1). The earlier
k = 16 SB gap (C 77 vs B 71%) does not survive on matched targets: C ≈ B ≈ D.
(2) k = 8, 7,976 targets, terciles of LP-solution change, fractional-set
Jaccard distance and changed rounded values: C − B ≤ +0.007 in every
stratum; no stratum where staleness favours dynamics. Consistent signal:
pretrained dynamics beats the same architecture with random weights
(C − R +0.028…+0.037, 8–10/10 instances in every stratum), i.e. pretraining
carries information — but no more than copying or a newly learned transition
extract from the LP observations. C's centred logit error grows fastest
(0.26 → 0.53) although its top-1 holds. Hypothesis "dynamics helps when the
anchor is stale" not supported on this data.

**CPU test 5 — equal-wall-time solver test (2026-12-29, pre-registered in
`results/latent_corr/solver_preregistration.md`; `tools/latent_prop_solver{,_analyze}.py`,
`results/latent_corr/solver_medium{.jsonl,_analysis.txt}`):** untouched medium
750061–750070 (hashes disjoint from fit/val/dev), 6 arms × 10, 2,000-node
limit, 4 workers, all runs certified (no LB > incumbent). LB in % of initial gap:
- **Primary, LB @ 120 s:** hybrid P0 26.9; full v3 21.3; anchor scorer P2
  23.4; copy+G P3 23.6; pretrained dyn+G P4 24.6; new transition+G P5 23.7.
  Every arm loses to the hybrid (≥9/10, p ≤ 0.006). Practical rule
  (P2 − P0 > 0) **fails**: −3.5 pp, 1/10. Same picture at 60/180 s and AUC.
- **Matched nodes / LP work:** all cached arms beat the hybrid 10/10
  (LB@1000 +0.92…+0.97 pp; full v3 +1.13), i.e. they keep 81–91% of full
  v3's per-node gain. P4 is the *lowest* of the four at 500/1000/2000 nodes
  and at matched LP iterations.
- **Cost:** nodes in 120 s: P0 1412, P1 260, P2 441, P3 450, P4 594, P5 466.
  Encoder calls ≈ 123 for all cached arms; propagation 13/17/56/22 ms per
  deep node under load (P2/P3/P4/P5). Peak RSS 0.90–1.05 GB.
- **Attribution (P4 vs P3/P5/P2 at 120 s) passes as pre-registered (8/2, 8/2,
  9/1) but is confounded by co-scheduled load:** encoder ms/call was 570–880
  for P4 vs 740–900 for P2/P3/P5 (same model, same ~123 calls; P0 290–620,
  P1 360–500). P4 has the highest propagation cost and the worst per-node
  bound, so its time advantage comes from cheaper encoder calls in its
  job slot, not better decisions. Treat the attribution pass as not
  established; a contention-controlled rerun would be needed to settle it.
- ~~Conclusion: cached scoring cannot pay for itself; hybrid best~~ —
  **WITHDRAWN.** The wall-clock endpoints of this registered run are invalid:
  thread oversubscription (see test 5b). Node- and LP-matched endpoints stand
  (replayed exactly in 5b).

**CPU test 5b — controlled timing rerun (2026-12-29, addendum in
`solver_preregistration.md`; `tools/latent_prop_solver_controlled{,_analyze}.py`,
`tools/latent_prop_breakeven.py`, `results/latent_corr/solver_medium_controlled{.jsonl,_analysis.txt,_diag3.txt}`,
`breakeven_controlled.txt`):**
- **Cause.** The registered run limited only PyTorch's threads. NumPy's
  OpenBLAS ran 4 threads per worker on 4 CPUs, which hit the per-node NumPy
  and PyTorch work of the cached arms hardest. Dev check, 600 nodes,
  4 concurrent copies: anchor scorer 105–109 s with default threads vs
  36–45 s at 1 thread.
- **Protocol.** One process at a time; all libraries and HiGHS at 1 thread;
  arm order shuffled per instance; identical warm-up; 180 s; same 10
  instances. Load ≈ 1.0 throughout; CPU ≈ wall. Bounds by node count match
  the registered run exactly for every run. All runs certified.
- **Primary, LB @ 120 s (Δ vs hybrid 30.4):**

  | Arm | Δ | Wins/losses | p |
  |---|---|---|---|
  | Anchor scorer P2 | +0.59 | 9/1 | 0.004 |
  | Copy + G P3 | +0.43 | 10/0 | 0.002 |
  | New transition + G P5 | +0.16 | 5/5 | n.s. |
  | Pretrained dyn + G P4 | −0.85 | 0/10 | 0.002 |

  **Practical rule (P2 − P0) PASSES.** At 180 s: P2 +0.84 (10/0), P3 +0.62
  (10/0), P5 +0.34 (8/2), P4 −0.79 (0/10). At 60 s and by AUC everything is
  level or behind: the gain appears after about 1–2 min.
- **Attribution fails clearly:** P4 − P3 −1.27 (0/10), P4 − P5 −1.01 (1/9),
  P4 − P2 −1.44 (0/10). Pretrained dynamics is not established.
- **Profile (whole 180 s run).**
  - LP: 25–27 ms/node, about 65–75% of wall time.
  - Encoder: 253–278 ms/call, about 126 calls, 32–35 s (18–19%), the same
    in all arms.
  - Rest of solver: 2.3–2.8 ms/node.
  - Per deep node: P2 1.4 ms; P3 3.2 ms (inference 1.9); P5 5.0 ms (3.6);
    P4 17.6 ms (16 ms of it the lazy re-rollout from the depth-6 anchor at
    every node, which grows with depth).
  - Peak RSS 1.4–1.6 GB.
- **Break-even (controlled).**
  - Allowed extra per deep node for the cached arm to match the hybrid's
    bound: about 9 ms at 120 s (median; range 6.5–19), 7–8 ms at 60 s.
  - Effective extra measured as time to 2,000 nodes vs the hybrid: P2 6.1,
    P3 7.3, P5 9.9, P4 19.3 ms.
  - This matches the outcomes: P2 and P3 win, P5 ties, P4 loses.
- **Reading.**
  - Cheap observation-conditioned scoring keeps about 85–90% of full v3's
    per-node gain and now beats the deployed hybrid at equal wall time
    (≥ 120 s, medium).
  - The cheapest arm (fixed anchor, no recursion) is best.
  - The world-model transition is not what helps.
- **Thread audit** of earlier timing results: `results/latent_corr/thread_audit.md`.
  `run_benchmark.py`'s thread limit comes after NumPy is imported, so it is
  ineffective. Macro-action timings (the "encoder 89%" figure) and the
  Phase A cost model are invalid; the main tables and SCIP comparisons need
  a check. Nothing has been rerun yet.

**Thread fix (2026-12-29).**
- New `bnb_wm/threads.py`:
  - `limit()` sets OMP, OpenBLAS, MKL, NumExpr, vecLib and BLIS to
    `BNB_THREADS` (default 1). It must run before NumPy and PyTorch are imported.
  - `torch_threads()`, `runtime_info()` (threadpoolctl, PyTorch, HiGHS, OS
    thread count) and `check()`.
- HiGHS `threads` = 1 is now set in `lp_backend._build` and `gomory`.
- Every timing entry point calls `limit()` at the top, guarded by
  `__main__`, so importing a tool as a library changes nothing:
  `run_benchmark`, `dive_baselines`, `imagined_dive`, `macro_action`,
  `latent_prop_solver`/`offline`/`supp`, `cut_headroom_scip`,
  `benchmark_solvers`, `latent_corr_collect`.
- `run_benchmark` records thread metadata: `threads` (with `violations`) and
  `highs_threads` on every row, `threads_parent` in `.meta.json`.
- Verified on 2 spawn workers: 1 OS thread; OpenBLAS, OpenMP, PyTorch and
  HiGHS all at 1; no violations.
- `threadpoolctl` is optional (installed in the cloud only; the lab PC falls
  back to the OS thread count).
- Tests: 524 pass, plus the 2 known `test_dataset` failures.

**Incremental propagation microbenchmark (2026-12-29,
`tools/latent_prop_incremental_bench.py`, `results/latent_corr/incremental_bench{.jsonl,_analysis.txt}`):**
- Setup: dev 750050/750051, 1,500 nodes, controlled. Each processed deep
  node caches its corrected full-variable (h, z, tokens); a child advances one
  step; the parent is freed after both children are processed.
- **Exact:** max logit difference 0.0 and choice agreement 1.0000 on 2,768
  nodes per arm. Identical trees. In fp16 storage: agreement 0.9989–0.9996,
  max logit difference ≤ 0.005.
- **Latency per deep node (replay → incremental):** pretrained dyn 16.1 → 8.1
  ms (0.41× on the same tree); copy 3.1 → 2.6; new transition 4.1 → 3.8.
  Dynamics stays above O(1): the causal Transformer still attends over the
  token history.
- **Memory:** about 740 live states at 1,500 nodes (open frontier), 500 KB
  each in fp32 (360 MB) or 250 KB in fp16 (180 MB); peak RSS +0.2–0.5 GB.
  This grows with the frontier, so estimate about 0.6 GB fp16 at 5,000 nodes.
- **Projection:** pretrained dyn's effective extra cost ≈ 19.3 − 8 ≈ 11 ms per
  deep node, against a break-even of about 9 ms. That puts it near P5, not
  a clear win, and it also has the lowest fixed-node quality. Incremental
  removes the cost outlier; it does not create a quality advantage.

**CPU test 6 Stage 0 — anchor-depth ablation offline (2026-12-29,
`tools/latent_anchor_offline{,_analyze}.py`, `results/latent_corr/anchor_offline_dev{.json,_analysis.txt}`):**
- Setup: existing Stage B heads, 3 seeds, dev trajectories 750051–750060.
  Every node deeper than d is scored from its depth-d ancestor.
- Metrics: SB regret recovery on the 880 Phase A probes (depth ≥ 7, same set
  for every d; fresh 0.152, PC-0 0.485), plus top-1 agreement with fresh v3.
- **Recovery by d (A / B / C / R / D):**

  | d | A | B | C | R | D |
  |---|---|---|---|---|---|
  | 0 (1 encoding) | 79 | 82 | 82 | 78 | 83 |
  | 2 | 81 | 81 | 82 | 79 | 83 |
  | 3 | 80 | 81 | 81 | 81 | 82 |
  | 4 | 82 | 83 | 83 | 83 | 84 |
  | 6 | 86 | 87 | 86 | 86 | 88 |

- **Decay is gentle:** from 127 to 1 shallow encodings, recovery falls only by
  about 4–7 pp. Agreement falls smoothly with distance from the anchor
  (about 0.60 at 1–2 steps to about 0.47 at 13–16), with no collapse beyond
  the 8-step training horizon.
- **Dynamics vs controls:**
  - C − B ≈ 0 at every d (regret ±0.002).
  - C − D slightly negative everywhere.
  - C beats R in agreement 9–10/10 at every d, and in regret at d = 0
    (8/2, p = 0.02). Pretraining carries information, but no more than copying.
  - D vs B: small but consistent agreement edge (+0.004…+0.012; 10/0 at
    d = 0, 2, 3).
- Caveat: the SB probes cover depth ≥ 7 only, so decisions at depth d+1…6
  (cached instead of fresh when d < 6) are covered only by agreement.
- **Reading:** a single root encoding plus cheap observation-conditioned
  scoring keeps about 80% of the fresh policy's regret gain offline. The
  dynamics hypothesis ("more valuable as encodings get rarer") is **not
  supported**: C ≈ B at every d, including d = 0. Stage 1 (longer-horizon
  refit) does not look necessary.
- **Proposed next step (not launched):** Stage 2, the solver test at
  d ∈ {0, 3, 6}, controlled, 3 dev-fresh instances first.
  - Arms: hyb-d, A, B-inc, C-inc, D-inc, plus R-inc at d ∈ {0, 3}.
  - Fresh untouched instances.

**CPU test 6 Stage 2 pilot — anchor depth in the solver (2026-12-29,
`tools/latent_anchor_solver{,_analyze}.py`, `results/latent_corr/anchor_solver_pilot{.jsonl,_analysis.txt}`,
pre-registered in `anchor_solver_preregistration.md`):**
- Setup: 3 fresh medium instances (750071–750073), 17 configs each (d ∈ {0, 3, 6} ×
  hyb/A/B/C/D, plus R at d ∈ {0, 3}). Controlled: 1 process, all threads 1, shuffled
  order, warm-up, 180 s. Incremental fp32 cache for B/C/D/R. Checks: no thread
  violations, load ≈ 1, every run certified. The pilot makes no claims (n = 3).
- **LB @ 120 s (% of initial gap), Δ vs hyb-6 (28.04):**

  | d | hyb | A | B | C | D | R |
  |---|---|---|---|---|---|---|
  | 6 | 0 | +0.58 | +0.33 | −0.08 | +0.30 | – |
  | 3 | −1.15 | **+1.62** | +0.98 | +0.90 | +1.29 | +1.03 |
  | 0 | −3.54 | +1.51 | +1.36 | +0.77 | +1.31 | +0.96 |

  At d ≤ 3, every learned deep scorer beats hyb-6 on 3/3; plain hyb-0 and hyb-3
  lose (PC-0 everywhere below depth d is weak).
- **Why:** fewer encoder calls (126 at d = 6 → 15 at d = 3 → 1 at d = 0; 25–30 s
  saved). That buys more nodes (A-3 4,341 vs hyb-6 3,826 in 120 s), while the
  bound per node stays about the same (LB @ 2,000 nodes: A-3 +1.02, A-6 +1.15).
- **At matched nodes / LP work** all arms cluster within 0.1–0.2 pt of each
  other at every d (C ≈ B ≈ R). The differences at 120 s are cost differences.
- Cost: deep path A 1.0–1.2, B 2.3–2.7, D 3.5–3.8, C 6.8–7.3, R 6.4–6.9 ms per
  deep node. fp32 cache peak 1.0–1.5 GB, RSS 3.1–3.9 GB vs 1.5–1.8 GB without
  a cache.
- **Pre-registered selection:** practical = **A-3**. Attribution depth d = 3,
  where C − B −0.08 (1/2), C − D −0.39 (0/3), C − R −0.13 (1/2) and C − A −0.72
  (0/3). Nothing favours the pretrained dynamics.
- **Confirmation (750074–750083, `anchor_solver_confirm{.jsonl,_analysis.txt}`;
  60 runs, all certified, no thread violations, load 0.85–1.08):**
  - LB @ 120 s: hyb-6 31.93; A-3 34.13 (+2.21), D-3 +1.79, B-3 +1.71,
    R-3 +1.29, C-3 +1.22. Every arm wins on 10/10 (p = 0.002).
  - **Practical claim PASSES:** A-3 − hyb-6 +2.21 pt, 10/0, p = 0.002. It holds
    at 60 s (+3.34), 180 s (+1.83) and for the AUC (+3.76), all 10/0.
  - A-3 cost: encoder calls 125 → 15 (28.7 s → 3.3 s), nodes in 120 s 3,489 →
    4,205 (+20%), 1.15 ms per deep node, no cache (RSS +0.3 GB).
  - At matched nodes, A-3 is also better (+0.72 / +1.15 / +1.35 at 500 / 1,000 /
    2,000 nodes, 10/0). So the learned deep scorer at d = 3 beats PC-0 below
    depth 6 per node as well, not only on throughput.
  - **World-model claim NOT established:**
    - C − B −0.49 (2/8, p = 0.01), C − D −0.57 (0/10), C − R −0.07 (5/5).
    - At matched nodes C ≈ B (−0.05 / −0.03 / +0.01).
    - Pretrained dynamics is no better than random-init dynamics, and slower
      than copying (7.5 vs 2.5 ms per deep node).
  - Reading: the gain is the cheap fixed-anchor scorer replacing 110 encoder
    calls, plus better deep decisions than PC-0. The dynamics adds no
    decision-relevant information beyond the cached embedding and the
    observed LP features ("information redundancy" hypothesis, user
    2026-12-29).
- **Decision (user, 2026-12-29):**
  - **A-3 is frozen as the best confirmed branching configuration.**
  - The current pretrained dynamics has failed to show incremental utility.
  - The world model continues as a separate track. Its first step is to find
    a *pre-action* prediction target with information A-3 lacks. Codex task
    `2026-12-29-wm-formulation` lists failures 1–12 that proposals must not
    repeat.
  - Next, if the revalidation passes: A-3 + periodic LP diving on medium and
    hard.

**World-model formulation review (Codex, 2026-12-29, archived in
`agent-bridge/archive/2026-12-29-wm-formulation/`):**
- Conclusion: no target currently justifies training. There is one narrow
  candidate: **work-aware branching among near-tied SB candidates.** Among
  candidates within 95% of the best product SB score, pick the pair whose two
  child LPs need the fewest simplex iterations. This is information A-3 does
  not have before branching.
- Eliminated, with reasons (failures 1–12): imagination/dive routes,
  completion quantiles, subtree scalars and distributional trees, latent
  repair, strategy switching, cut-lift prediction, bound-only lookahead and
  reconstructing both child vertices.
- **Verified here:**
  - The companion script reproduces exactly: SB on v3 top-5 − full v3
    +0.511 at 1,000 nodes; C − A +0.003 at 2,000 nodes and −0.987 at 120 s.
  - Sensitivity: a successor to A-3 can spend 1.6 / 3.4 / 7.2 ms extra per
    node for a +0.25 / 0.5 / 1.0 pt gain.
  - The Set Cover Lagrangian bound D(y) is correct.
  - "Fixing a fractional basic column with the old duals gives zero lift"
    follows from r_j = 0.
  - One transcription slip: the C − B interval at 120 s is [−0.74, −0.19],
    not [−0.94, −0.19].
- Citations were opened by Codex; not rechecked here (arXiv unreachable).
- Correct caveat: the SB headroom (+0.51) was measured against full v3, not
  A-3.
- **Review of the proposed 4-seed solver test:**
  - Intervening only at the first 32 deep nodes cannot plausibly move LP
    seconds by ≥ 5% or closure by ≥ 0.25 pt. CPU test 1 showed isolated
    interventions do not persist.
  - Proposed instead: first an **untimed static screen** at A-3's own deep
    states, measuring:
    - how often near-ties (≥ 95% of the best product) occur among the top-2
      and top-5;
    - the iteration difference between tied candidates' child solves,
      relative to the per-node LP cost;
    - whether the iteration ordering is stable on re-probe.
  - Only if ties are frequent and the work differences are large: a solver
    test intervening at every deep node, with the probe-subtracted clock as
    the optimistic bound.
  - Waits until the revalidation finishes.

**Controlled revalidation vs PC-0 and SCIP (DONE 2026-12-29, `tools/revalidate_controlled{,_analyze}.py`,
pre-registered in `results/latent_corr/revalidation_preregistration.md`;
results `revalidation_medium.jsonl` + `_analysis.txt`):**
- Arms: pc0, hyb6, A3 and SCIP default (1 thread).
- Instances: medium 750084–750093, 300 s each. 40/40 runs, no thread
  violations, all certified, all time out (none solved).
- **All 4 pre-registered claims PASS** (LB @ 300 s, % initial gap closed,
  Holm over 4, each 10/0, Holm p 0.0078):
  - pc0 42.89, hyb6 49.52, A3 51.71, SCIP 32.83.
  - A3 − pc0 +8.82; hyb6 − pc0 +6.63; A3 − SCIP +18.89; hyb6 − SCIP +16.70.
  - Same direction at 60 s and 120 s (A3 − pc0 +7.34 / +8.12, 10/0).
  - A3 − hyb6 +2.19 at 300 s (not a pre-registered claim here; confirmed
    earlier at 120 s).
- Proven gap @ 300 s: A3 13.58% vs SCIP 15.94% and pc0 16.51%
  (A3 better than both, 10/0).
- **SCIP wins on primal side** (honest caveat): primal gap @ 300 s
  SCIP 0.06% vs A3 2.35%, pc0 3.51%; primal integral SCIP 0.010 vs A3 0.034.
  Our B&B has no primal heuristics; the dual-bound advantage is what A-3
  delivers. SCIP is default settings, single thread, so this is a
  dual-bound comparison, not "beats SCIP".
- Cost: A3 encoder 15 calls / 8.8 s vs hyb6 125 / 30.4 s.
- Checks:
  - SCIP's bound is traced on every solved node, and each run's final
    bound/incumbent is appended at termination in the analysis.
  - All arms start the clock at solve start (SCIP model build 0.02 s, outside
    its clock).
  - The final bound equals the last logged row in all runs checked.

**Warm-start fix + three-way diagnostic (2026-12-29, `tools/basis_threeway{,_analyze}.py`,
`results/latent_corr/basis_threeway.jsonl` + `_analysis.txt`):**
- **Fix:**
  - `LPBackend` installs the parent basis with `setBasis(HighsBasis)` and
    checks the return status.
  - A rejected basis is counted, logged once and solved cold explicitly.
  - Cut rows are padded as basic; empty rows are kept.
  - `basis_mode` / `BNB_BASIS_MODE` selects `parent` (default), `legacy` (old
    behaviour) or `cold`.
  - Old `bnb_solver.py` fixed the same way. These were the only two
    `setBasis` calls.
- **Tests:** 10 regression tests in `tests/test_warm_basis.py`. Full suite:
  534 pass, 2 known `test_dataset.py` failures.
- **Diagnostic:** A-3 to 1,000 nodes on medium 750110–750114, each mode,
  controlled, no thread violations.
  - LP iterations: parent 0.33× legacy, 0.18× cold (5/5).
  - LP time: parent 0.47× legacy, 0.34× cold.
  - Wall per 1,000 nodes: cold 46 s, legacy 36 s, parent 21 s.
  - **Parent and legacy trajectories are node-identical on 5/5** (same
    nodes, bound to 1e-12, same LP sequence). Cold diverges on 1/5
    (degenerate vertex).
  - Replay of 5,000 node LPs: 0 status and 0 objective mismatches across
    modes; fractional sets 100% identical.
  - Probe (cleared + parent basis) vs real child:
    - legacy: Spearman 0.138, exact 0.2%, real/probe median 2.84
      (reproduces the screen's 0.11);
    - parent: Spearman 0.989, exact 70.9%, median 1.00.
- **Near-tie smoke under the fix** (750100, 150 nodes,
  `neartie_smoke_parentbasis.jsonl`):
  - fidelity Spearman 0.985; up/down order agreement 98% (was 48%);
  - h1r 100%, h2 92.6% exact;
  - trajectory unchanged by the probes;
  - savings at τ = 0.95 still small (K vs S 1.1%, vs J 0.8%; one instance only).
- **Legacy-basis records:** kept in `results/latent_corr/legacy_basis/`
  (screen 750100 at 2,000 nodes, cold probes; legacy smoke).
- **Interpretation:**
  - Node-indexed results for A-3 stand, because its trajectories are
    unchanged.
  - Every wall-clock result predates the fix and must be treated as
    legacy-basis. LP was about 90% of PC-0's wall time, so PC-0 gains the
    most, and the A-3 / hybrid margins over PC-0 may shrink.
  - SCIP is unaffected.
- **The probe-fidelity problem was this bug, not a property of HiGHS.** It
  is no evidence of partially observable solver history.

**Revalidation rerun under the corrected warm start (DONE 2026-12-29,
`BNB_BASIS_MODE=parent`; `results/latent_corr/revalidation_medium_parent.jsonl`,
merged with the unchanged SCIP rows in `revalidation_medium_parent_plus_scip.jsonl`,
`revalidation_medium_parent_analysis.txt`, `revalidation_legacy_vs_parent.txt`):**
- Same instances, 300 s, pre-registration unchanged. 30/30 B&B runs; no thread
  violations, load1 0.81–1.08; all certified, all time out.
- SCIP rows reused: instance hashes match on all 10 seeds, same thread
  settings and machine (SCIP doesn't use `LPBackend`).
- **All 4 pre-registered claims PASS again** (LB @ 300 s, % gap closed,
  Holm over 4, each 10/0, Holm p 0.0078):
  - pc0 46.36, hyb6 52.70, A3 55.23, SCIP 32.89.
  - A3 − pc0 +8.86; hyb6 − pc0 +6.34; A3 − SCIP +22.34; hyb6 − SCIP +19.81.
  - Same at 60 s and 120 s (A3 − pc0 +7.91 / +8.43, 10/0).
- **The fix didn't shrink the margins.** Every arm gained about the same
  (common L0/U*, paired, 10/0 each): pc0 +3.40, hyb6 +3.08, A3 +3.42.
  Nodes in 300 s roughly doubled (pc0 10.7k → 19.9k, A3 9.6k → 17.6k).
- Proven gap @ 300 s: A3 12.56% vs pc0 14.57% (10/0) vs SCIP 15.94% (10/0).
- SCIP still wins clearly on the primal side: primal gap @ 300 s 0.12% vs A3 2.12%, pc0 2.14%.
- Cost: A3 encoder 15 calls / 13.3 s (legacy 8.8 s, same call count; not
  investigated); hyb6 125 / 34.1 s.
- **Break-even inference budget** (time t_X at which arm X first reaches
  pc0's LB @ 300 s; budget = 300 − t_X + its current encoder time; assumes LB(t)
  is otherwise unchanged):
  - A3: t_X median 62 s (range 41–94); budget median 251 s, min 220 s
    (~17 s per encoder call). Legacy: 245 / 193 s.
  - hyb6: t_X median 111 s; budget median 222 s, min 172 s (~1.8 s per call).
    Legacy: 225 / 158 s.
- Legacy-basis results stay in `revalidation_medium.jsonl` / `_analysis.txt`.
- **Encoder-time increase explained (8.8 → 13.3 s, recorded profile only):**
  - `encode_time` is not just GNN inference. It also includes building the
    observation and the zero placeholder at every deep node.
  - Those per-node costs are unchanged (obs 362 → 352 µs, zeros 158 →
    137 µs per node). Node count rose 1.84×, so they rose from 5.0 to 8.6 s.
  - GNN calls themselves: 3.40 → 3.96 s for 15 calls (227 → 264 ms per call,
    +16%, higher on 9/10 seeds).
  - Isolated per-call check (`tools/encoder_timing_check.py`,
    `encoder_timing_check.jsonl`; 750084, 300 s per mode, idle machine):
    - all 15 GNN calls fall in the first 4.4 s;
    - no first-call outlier (first 239 / 228 ms);
    - calls range 192–290 ms;
    - this time parent was *faster*: 3.20 s vs legacy 3.88 s. The revalidation
      had the same seed at 4.71 vs 3.48 s.
    - → The GNN difference is run-to-run timing noise of about ±20–35% on
      ~3–4 s totals, not an effect of the basis mode. Runtime claims should
      quote the GNN share as about 3–5 s per run, not a precise figure.
  - The honest A-3 model overhead is about 33 s per 300 s run. That covers GNN,
    deep observations, leaf probability, path replay, features and the direct
    head. "encode 13.3 s" understates it.
- **World-model budget vs corrected A-3** (`wm_budget_vs_A3.txt`):
  - Method: a hypothetical WM that adds d pts to A-3's LB curve. Break-even
    overhead T is the time A-3 needs to gain its last d points (offset model;
    the "growing" model, d·t/300, gives about 10% less).
  - d = 0.25: T median 13 s (min 10), 0.74 ms per node.
  - d = 0.5: T median 26 s (min 21), 1.4 ms per node.
  - d = 1.0: T median 50 s (min 40), 2.9 ms per node.
  - A-3 gains 1.23 pts over its last 60 s.
  - For scale: one GNN encode costs about 260 ms, and A-3's deep-node direct
    head about 0.44 ms per node.
  - So a per-node WM must cost ≤ 1–3 ms (no GNN re-encode per node), or must
    run only at a few hundred nodes.
- **Corrected near-tie screen: gate FAILS, conclusively** (2026-12-29;
  `results/latent_corr/neartie_medium.jsonl`, `_analysis.txt`, `_fidelity.txt`;
  result section in `neartie_preregistration.md`).
  - Setup: 10 instances, 19,850 deep nodes.
  - Probe fidelity is good: Spearman 0.991, h1r 100%, h2 92.1%, up/down
    order 98.5%.
  - Top-5 at τ = 0.95: K ≠ S on 9.6% of nodes; saving K vs S 1.16%, vs J
    1.09%; ≥ 5% on 0/10 instances.
  - Even at τ = 0.85 the saving is only 3.8%.
  - **Cost-aware near-tie hypothesis dropped for this family.** This was the
    strongest pre-action WM target identified so far. Next step is to revisit
    the formulation, not to train another dynamics model.
  - **Closed as a negative result** (user decision 2026-12-29).
  - **Separate research lead (kept):** exact product SB over A-3's top-5 cuts
    SB regret from 0.210 to 0.041 (990 sampled nodes; 80.5% of A-3's regret).
    - This is offline ranking headroom only. Whether it improves bound
      progression at matched nodes is untested.
    - Next question before any training: does exact SB reranking of A-3's
      shortlist improve the real search?
    - A learned replacement must fit about 1–3 ms per node (see budget above).
    - Open theory questions (user): counterfactual LP-response prediction;
      learned simplex reoptimisation from basis/tableau/dual sensitivity;
      decision-aware prediction under the per-node budget.
    - No WM experiments or training yet.
  - **User's counterfactual-branching review** (2026-12-29,
    `docs/research/counterfactual-branching.md`, `tools/branch_response_audit.py`,
    output `docs/research/branch-response-audit.txt`).
    - Proposal: keep the WM central, but have dynamics predict the LP
      response to *unexecuted* branching actions (tableau estimate + learned
      residual), then test reuse of predicted children for a second decision.
    - Checked here: the arithmetic follows from the audit output.
      - top-k regret 0.2103 / 0.1135 / 0.0817 / 0.0576 / 0.0410 → reductions
        46 / 61 / 73 / 80.5%;
      - top-3 = 76% of the top-5 reduction;
      - min5 ≠ SB5 58.5%; paid split verification wins on 4/10.
      - A-3 and top-5 regret match `neartie_medium_analysis.txt` independently.
    - Audit script rerun after the diving runs (2026-12-30): output identical
      to `docs/research/branch-response-audit.txt`.
    - Not yet checked:
      - external citations (Yang et al. generalized SB; DLL 2402.03086; DIPOL
        2402.02596; Qian et al. AISTATS 2024; PlanB&B 2511.09219).
    - Proposed Stage 1 (not approved to run yet): exact top-3 / top-5 product SB
      reranking at every deep A-3 node.
      - Gate: ≥ +0.5 pts gap closed at 1,000 nodes, ≥ 3/4 dev instances,
        improvement at matched ordinary LP work.
      - Hook: `shallow_rerank="sb"` + `rerank_k`; A-3 deep nodes need to expose
        their scores (about 10 lines in `tools/latent_prop_solver.py`).
      - Probes cost about 87 ms/node for top-3, so this is an oracle headroom
        test (node- and LP-work-matched), not a time-matched one.
- **A-3 + periodic LP diving, medium: DONE, all 3 pre-registered claims PASS**
  (2026-12-30; `results/latent_corr/dive_preregistration.md`; arms `A3`,
  `A3dive`, `pc0dive` in `tools/revalidate_controlled.py`;
  `dive_medium.jsonl` + `dive_medium_analysis.txt`; SCIP rows reused, hashes
  match; parent basis; no thread violations; 0 dive covers rejected; all runs
  timeout, LB ≤ incumbent).
  - Claim 1, A3dive primal gap @ 300 s < A3: 0.27 vs 2.60 % (9/0, Holm 0.0078).
  - Claim 2, A3dive primal integral < SCIP: 0.0058 vs 0.0155 (8/2, Holm 0.027).
  - Claim 3, A3dive LB @ 300 s > SCIP: 56.18 vs 33.48 % (10/0, Holm 0.0059).
  - Secondary: primal gap @ 300 s vs SCIP 0.27 vs 0.59 %, 6/4, not significant.
  - Dual cost of diving (A3dive − A3, % gap closed): −0.23 @ 60 s, −0.26 @
    120 s, −0.29 @ 300 s (2/8, p 0.027); about 5% fewer nodes.
  - Proven gap @ 300 s: A3dive 10.55 vs A3 12.52 vs SCIP 15.94 (better
    incumbent outweighs the small LB loss).
  - Dive activity: root dive 1.4 s, improves incumbent 10/10; 86 node dives
    per run, 19.4 s (6.5% of 300 s); only 8 node dives in total improved the
    incumbent (0.8/run).
  - Primal gap progression (A3dive, %): 1.25 @ 5 s, 1.20 @ 10 s, 0.46 @ 60 s,
    0.27 @ 300 s (SCIP 34.2, 2.44, 1.31, 0.59).
  - The primal gain is LP diving, not the model: pc0dive also reaches 0.68 %
    @ 300 s; A-3's contribution is the dual bound (+9.2 pts over pc0dive).
  - **Hard tier (A3dive, A3, SCIP; 750300–750309; 600 s): all 4
    pre-registered claims PASS** (Holm over 4, all Holm p 0.0078):
    - A3dive primal gap @ 600 s < A3: 0.50 vs 2.32 %, 9/0 (one tie).
    - A3dive primal integral < SCIP: 0.0077 vs 0.0479, 9/1.
    - A3dive LB @ 600 s > SCIP: 23.5 vs 13.5 % gap closed, 10/0.
    - A3 LB @ 600 s > SCIP: 23.8 vs 13.5, 10/0.
    - Secondary: primal gap @ 600 s vs SCIP 0.50 vs 2.52, 7/3, p 0.065 (n.s.).
      A3 alone vs SCIP on primal gap is a tie (2.32 vs 2.52, 3/7).
    - Proven gap @ 600 s: A3dive 27.9, A3 29.1, SCIP 32.8 % (A3dive 10/0 vs SCIP).
      No arm proves optimality; all 30 runs time out.
    - Diving costs −0.21 pts of LB @ 600 s (1/9). Root dive 7.1 s, improved
      the incumbent on 10/10; 32 node dives per run (7.2 % of time), only 6
      improving dives in total. 0 covers rejected, no thread violations,
      certification ok.
    - Files: `dive_hard.jsonl`, `dive_hard_analysis.txt`;
      `tools/dive_analyze.py` now takes `--arms`/`--tl` and SCIP rows from the
      same file (medium output re-checked: identical apart from the Holm label).
  - Proposed secondary ablation (user, not yet run): A-3 without diving vs
    root-only diving vs periodic diving. Only 8 of about 860 periodic dives
    improved the incumbent; the size of those 8 improvements is unchecked.
- **Stage 1, exact SB reranking of A-3's top-k: GATE PASSED for both top-3
  and top-5** (2026-12-30; `results/latent_corr/stage1_preregistration.md`;
  `stage1_medium{,_ref}.jsonl`, `stage1_medium_analysis.txt`).
  - Medium 750460–750463 (fresh); 2,000 nodes; U* from 300 s A3dive runs.
  - Controls clean: hashes match, no thread violations, parent basis, root LP
    identical across arms.
  - Δ LB vs A-3 (% gap closed), all 4/4 positive:

    | Nodes | SB3 | SB5 | R3 | R5 |
    |---|---|---|---|---|
    | 250 | +0.78 | +1.04 | −0.18 | −0.52 |
    | 500 | +0.88 | +0.97 | −0.31 | −0.61 |
    | 1,000 | +0.73 | +0.77 | −0.52 | −0.80 |
    | 2,000 | +0.97 | +1.03 | −0.37 | −0.68 |

  - Matched ordinary LP work: SB3 +0.62, SB5 +0.68 (4/4); vs random control
    at 1,000 nodes: SB3 +1.25, SB5 +1.56 (4/4).
  - The gain does not fade with depth of the search; top-3 captures almost
    all of top-5's gain. Random choice within the top-k hurts, so A-3's
    ranking is informative but its top-1 is often not the best.
  - Cost: about 12 ms per probe LP; 73 ms (top-3) / 122 ms (top-5) per node.
    Wall at 2,000 nodes: A3 32 s, SB3 184 s, SB5 284 s. Not time-competitive;
    this is headroom only.
  - Rough budget (not pre-registered): A-3 gains about 0.26 pts/s between
    1,000 and 2,000 nodes, so +0.73 pts ≈ 2.8 s of A-3 search, about
    2–3 ms per node for a predictor that matched SB3.
  - User review of dynamics objectives and planning (`e01b4f6`,
    `docs/research/dynamics-objectives-and-planning.md`,
    `tools/dynamics_target_audit.py` on `neartie_medium.jsonl`, 750100–750109).
    Checked 2026-12-30 (code read, numbers matched to the committed output):
    - the headline numbers in the summary all match the output: 24.2/42.0/8.6/27.0%,
      0.2313/0.1474/0.1137/0.2846/0.3603, 68.9%, 31.6%→84.5%, 3,926 / 0.710 / 0.100 /
      51.6%, 6.9%, 96% (0.732/0.766);
    - the script rerun is deferred until the hard-tier timed runs finish; the
      citations are unchecked.
    - My notes:
      - Proposal dominates over stale ranking: 81% of inherited-two regret is a
        missing candidate (`proposal share 2`), and reusing the parent's order
        for the surviving pair costs only 0.074 regret. Successor proposal
        (objective 3) has stronger support than interaction (objective 4).
      - Interactions are small: mean |I| 0.10 vs mean gain 0.71, and only 6.9%
        change more than 2×. The additive forecast is a strong baseline.
      - Up gain > down gain for 85% of candidates; a direction-only prior is
        the baseline for objective 1.
      - Child proposals use A-3 on the real child LP, so 0.1137 is an upper
        bound for an imagined child, not a world-model result.
      - L(s_ab) = L(s_ba) holds because the LP depends only on the bounds; the
        order loss only constrains sequential (path) models, and infeasible
        children (L = +∞) need handling.
  - Pre-registered consequence: analytical simplex estimate + learned
    residual dynamics (Stage 2: residual analysis).
  - **Ultimate objective (user, 2026-12-30, `docs/research/solver-objective.md`):**
    minimise the time-integrated primal-dual gap (1/T)∫(U − L)/U dt on
    medium/hard; time to optimality on easy.
    - Pre-action information contract: the world model sees only the parent
      state; child or grandchild observations are supervision only.
    - The controller decides when planning is worth its cost (value of
      computation).
    - Target extra overhead: about 1 ms per node.
    - A target counts only if it names a mechanism that lowers this objective.
    - Success criteria include beating A-3 + diving and matched direct
      predictors, and planning on vs off with identical weights.
  - User time-to-quality analysis (`tools/time_to_quality.py`, `49d1517`),
    checked 2026-12-30 (script read; numbers in the summary match
    `docs/research/time-to-quality.txt`):
    - time-mean gap: A3dive 12.27 vs SCIP 18.69, 10/10;
    - 15% gap reached by A3dive on 10/10 in mean 37.9 s, SCIP 2/10;
    - delay penalty 0.086 pp per ms per node.
    - Caveat: A3dive reaches SCIP's final 300 s *gap ratio* in a median of
      16 s, but reaching both SCIP's LB and SCIP's incumbent happens on only
      6/10, median 160 s. The early gap lead is partly the diving incumbent.
    - Caveat: peak RSS (3.47 vs 1.17 GiB) is the whole worker process,
      including torch and the loaded model. pc0dive, which makes no deep
      neural calls, still uses 3.1 GiB. Search memory has not been measured
      separately.
    - The script rerun is deferred until the hard-tier timed runs finish.
  - **Stage 2A/2B: pre-registered, approved 2026-12-30, queued after the
    hard tier** (`results/latent_corr/stage2_preregistration.md`,
    `tools/stage2_screen.py`, `tools/stage2_analyze.py`; medium
    750470–750473; 32 sampled deep nodes each).
    - Measures: tableau vs exact, interactions, follow-up proposal quality,
      and two-step planning vs one-step SB3.
    - Gates fixed in advance: Q1 headroom beyond one-step, Q2 value of
      successor prediction, and the ≥ 50% tableau capture rule.
    - n = 4 is a screen; needs independent confirmation before any claim.
    - Audit reruns (2026-12-30, machine idle): `dynamics_target_audit.py` and
      `time_to_quality.py` reproduce their committed outputs byte for byte.
  - **Stage 2A/2B RESULT (2026-12-30; `stage2_medium.jsonl`,
    `stage2_medium_analysis.txt`; 4 × 32 = 128 nodes; trajectory check
    identical to plain A-3; 0 thread violations; 0 % excluded for unresolved
    probes; 0 certified-closed children).**
    - 2A tableau: FAILS. It captures −4.9 % of A-3's one-step top-3 regret
      (0.157 → 0.165) at 15 ms for the top-3 (bar: ≥ 50 % at ≤ 1 ms). It is
      always a valid lower bound but about e^4.8 ≈ 120× too small; it ranks
      like SB only 42 % of the time.
    - 2B Q1 headroom beyond one-step: PASS. SB3 two-step regret 0.152 (≥ 0.07)
      and differs from the two-step oracle on 58.6 % (≥ 20 %).
    - Two-step regret: A3 0.173, SB3 0.152, random 0.195; additive (parent SB
      only) 0.078; inherit 0.060; refresh3 0.053; refresh1 0.102.
    - Crossed 2×2 (supported subset = all 128): A inh+add 0.078, B inh+exact
      0.060, C ref+add 0.080, D ref+exact 0.053.
      - Successor effect +0.002 = 1.6 % of SB3's 0.152 (bar 25 %): NO.
      - Interaction effect +0.023 = 14.8 %: NO.
      - Pre-registered "refresh3 beats additive by ≥ 25 %": 16.4 %, NO.
    - Decision table: no row fires.
      - Most of the two-step gain (48 % of SB3's regret) already comes from
        the planning objective applied to parent-level exact SB gains with
        additivity (cell A).
      - Refreshed proposals and exact child gains add little on top.
    - Supplementary oracle (maximises the two-step objective directly): SB3
      regret 0.077, B inh+exact 0.030; same ordering.
    - Child level: A-3 rescoring a real child costs 1.2 ms; its refreshed
      top-3 holds the child SB winner 58 % of the time vs 32 % for the
      inherited pool.
    - Caveat: everything is relative to exact SB of all candidates at the
      parent, which is the expensive part (27 s per sampled node here).
      Stage 2C (solver-integrated, needs approval) must show any gain turns
      into faster proof progress.
  - **Stage 2C (2026-12-30; `stage2c_preregistration.md`, fresh medium
    750480–750483, 2,000 nodes): SB3 REMAINS STRONGEST.**
    - Codex's post-hoc Stage 2 finding (SUM3 0.0639 vs ADD3 0.0782 vs SB3 0.1517
      two-step regret) reproduced exactly (`tools/stage2_scoring_controls.py`).
    - In the solver every alternative loses to SB3 on 4/4 instances at 1,000
      nodes: OFF3 −0.47, SUM3 −0.80, EX2 −0.99, ADD3 −1.00 pts. It is the same
      at matched LP work and at 250/500/2,000 nodes.
    - SB3 vs A-3: +0.68 at 1,000 nodes, 4/4 (Stage 1 +0.73); a replication on
      fresh seeds.
    - The offline two-step regret objective is anti-aligned with bound
      progress. Do not choose dynamics targets or controllers from it.
    - Per the decision table: efficient one-step counterfactual prediction
      (product of the predicted directional gains) and alternative planning
      objectives.
    - Arms live in `tools/latent_prop_solver._stage2c_rerank` (core solver
      unchanged); analysis `tools/stage2c_analyze.py`.
  - **DPfast check (2027-01-02, dp-fast.md, commit 5f13cfd):** C++ kernel;
    identical trajectories to DP on all 8 seeds, max gain error 1.3e-15;
    overhead 0.64–0.84 ms/node (mean 0.72; reference 1.57–2.08) → meets the
    pre-registered ≤1 ms conditional allowance with the +0.39 quality pass
    (not the 0.5 ms target). Equal wall time still −0.21 pp (3/8); with
    inference free −0.05 (5/8) — residual deficit is LP time (+1.2 s/2,000
    nodes). Directional contrast flips only 3/485 decisions (0.6%).
  - **E3.1 + DP confirmation (2027-01-02):** E3.1 hiding cuts from the encoder
    restores baseline (hard −0.47 → −0.03), no cut benefit; visible cut rows
    change A-3's top-1 on 45–60% of encoder calls → parity cuts stay
    deprioritised. DP on fresh 750500–507: +0.39 @1000 (8/8), matched work
    +0.375 (8/8), 52% of SB3 headroom — quality gates PASS, but overhead
    1.58 ms/node → pre-registered FAIL; loses at equal wall time (−0.67,
    1/7). Final verdict + production config (A-3 + diving, unchanged):
    docs/research/final-verdict.md.
  - **E3 + B/D (2027-01-02, e3-bd-preregistration.md):** E3 root parity cuts in
    A-3 + diving — no subset improves fixed-node progress (only medium viol
    +0.07, 4/5) and every arm loses at equal time on both tiers; full pool
    ×3.9 LP time. → deprioritise this cut pool. Confound: A-3's encoder sees
    cut rows (trained without) — one cut costs −0.47 pts on hard 5/5, likely
    policy disruption; hidden-from-encoder arm not run. B+D: parent basis is
    already best; hindsight choice among existing bases −0.4% / −2.7% → closed.
  - **Path E — CG separation headroom (2027-01-01, cg-headroom.md):** best
    rank-1 CG (continuous multipliers, 5 rounds × ≤10 cuts, 30 s CG-MIP,
    seeded) closes 0.45% of the gap on medium and 0.00% on hard — equal to
    zero-half alone — vs 6.1% / 3.1% for 4 branching expansions. MIP finds
    more-violated cuts (0.23 vs 0.14) without more closure; no separation
    certificate obtained (dual bounds trivial) → pre-registered verdict
    INCONCLUSIVE; achieved headroom negligible.
  - **Stage 6 feasibility (2027-01-01, stage6-wm-assisted-training.md; no
    training):** frozen EW carries no linearly detectable information about
    DP's candidate-relative errors (LOIO R²: EW states −0.047 ≈ random
    features −0.050; DP h alone −0.026); EW/DP centred errors correlate 0.88;
    optimal EW/DP ensemble adds ≤ 0.3 pts (DP 44.3–44.7%). Low prior for
    world-model-assisted training; matched 5-arm design (DP0, DP-GT, DP-EW,
    shuffled and random teachers) drafted, not run.
  - **Stage 5 RESULT (2027-01-01): EW FAILS; investigation closed (no solver
    runs).** Offline (report, exploratory): EW 21.4% recovery vs matched
    direct DP 44.6% (C-rel 17.4%); EW worse than DP on 1a (−11.9%), 1b
    (−10.7%), turnover (−3.9%), net (0/5). Entity labels add +0.001;
    residual share 0.15; shuffling latent states collapses EW (−88%).
    Separate positive, non-pre-registered finding: the new LP-entity /
    replacement-pressure information lifts a direct predictor to 44.6%
    offline (DP); any solver test of DP needs its own pre-registration.
    stage5-economic-transition.md §7.
  - **Stage 5 design (2027-01-01, stage5-economic-transition.md; not trained):**
    asymmetric economic transition model EW (up: G-rel2 aggregate; down:
    entity heads on priced rows + 48 pressure-filtered columns, conditioned
    on the latent child state, weighted by exact y / |r|) vs matched direct
    pooled predictor DP (same features) and EW-agg (no entity labels).
    Entity labels: 39,380 matched chosen down children (16.5%; early-search,
    72% A-3 top-1) → auxiliary only; primary supervision = unbiased
    aggregates for all six children. Est. training ~1–1.5 h CPU; inference
    EW ~1.1–1.3 ms. Claims 1–3 with stop rules; fresh solver seeds
    750500–750507. Tests: 534 pass, 2 known failures.
  - **Final sprint S1–S3 (2027-01-01; final-sprint.md):** S1 G-rel2 (fixed
    component units): components calibrated (other-rows MAE 0.156→0.050) but
    decisions unchanged (17.8% thr, not attributed vs C-rel); D2 O4 with G-rel2
    82.7%. S2 replacement pressure (incl. fractional columns) recalls 0.48 of
    slackening distant-row gain at K=32 on down children (random 0.24, best
    earlier 0.27) — PASS; up side marginal. S3 entity scorer in-solver cost
    0.89–1.09 ms (+StructCache 1.03–1.24) — ~2× over the 0.5 ms target.
  - **Stage 4A.3 D1–D5 (2027-01-01, saved data):** gain concentrated (k90 = 17
    entities; global families k90 ≈ 10). Oracle: exact global components lift
    G-rel from 16% to 74% SB3-regret recovery (incident rows alone 27%).
    Columns screened well by parent |r| (R64 0.86), but non-incident rows
    that go slack are found by no cheap score (≈ random). G-rel's ranking
    errors are structured (shrinkage): 16% vs ~50–70% for random noise of the
    same size; α = 0.25 interpolation → 63%. Bug found: G's component head
    was supervised on s.d.-scaled targets while its sum was supervised in raw
    units (confounds 3B/3E G-vs-D). Next per table: analytical screening rule
    for slackening rows. stage4a3-economic-events.md §8.
  - **Stage 4A.2 closed; 4A.3 drafted (2027-01-01):** hard active-set
    reconstruction closed. Theory note stage4a3-economic-events.md: entity
    targets e_i = y_i s'_i, f_k = r_k±·movement (exact weights, linear
    aggregation, non-unique per entity); warns that "other rows"/R± were
    already unpredictable in 3B; data identify entity targets only for
    matched chosen children, aggregates for all six. Draft diagnostic D1–D5
    with stop rules, not run.
  - **Stage 4A.2 Q1–Q3 (2027-01-01, saved matched pairs):** active systems
    well-conditioned (cond median ~230), full rank, square 84–88% (A[P,F]).
    Operator structure confirmed: null-space dim median 37; Δr on parent
    fractional columns only on leaving columns (but 2.6% of all Δr).
    Reconstruction from the true child active set is exact (R=1) where it
    applies (84%), but ONE row/column error drops mean recovery to 0.03–0.12
    (>95% negative prices); ≥2 errors ≈ 0. Hard active-set reconstruction
    dropped; probabilistic/continuous variants remain open.
    stage4a2-active-system.md §8.
  - **Stage 4A.2 theory (2027-01-01, stage4a2-active-system.md):** the λ→0
    candidate direction is B⁻¹'s row for x_j; it removes fractional
    interference (slope x_j / 1−x_j > 0) but its kink walk is the long-step
    dual ratio test = the Stage 2A tableau penalty, already measured at ~1/120
    of the gain. Obstacle = finite movement (~99 dual pivots per child).
    New: Δy is dense in rows but Δr_F is supported only on columns leaving F;
    intrinsic dimension ≈ active-set change (~40–50); y_c = exact solve given
    the child active set. Proposed saved-data checks Q1–Q3 await approval.
  - **Stage 4A.1 checks (2026-12-31, saved data):** (1) degeneracy hypothesis
    refuted — at-bound zero-reduced-cost columns ≈ 0; the entire slope deficit
    is the fractional-sibling penalty (removing it restores slope ~100%).
    (2) 88,609 child duals recovered by matching (49.6%); Δy changes ~160 rows
    with ~40 active-set changes; copying the top-50 rows (or incident rows)
    recovers 0% of the gain → dual response not compressible coordinate-wise;
    direct dual prediction much less attractive. stage4a1-reformulation.md §10.
  - **Stage 4A closed / 4A.1 theory (2026-12-31):** 4A closed as a failed
    screen (caveats: 'beats local' unestablished; historical rays not capped at
    α=1 — verdict unchanged). 4B on hold. Theory (stage4a1-reformulation.md):
    a positive-slope direction always exists when g > 0 (toward the child dual
    optimum), so the 93% no-slope rate is the direction's failure; the steepest
    direction is a phase-1 LP on the optimal face (reoptimisation-class work);
    probes average ~99 dual simplex pivots. Proposed reformulation: learn child
    duals ŷ_c directly, evaluated exactly as a valid bound D_c(ŷ_c) (O(nnz)),
    trained self-supervised. Next checks await approval.
  - **Stage 4A (2026-12-31, saved data, exploratory): FAIL.** Price-ray child
    dual bounds: the exact candidate-conditioned direction gives a nonzero
    lift on only 6.5% of candidate-sides (gate 20%), recovering a median 0.3%
    of the true gain. It is blocked at once by a price (57%) or reduced cost
    (43%) hitting zero. It still distinguishes 34% of nodes and correlates
    +0.19 (5/5) with G-rel's centred residual. CG-2, local and historical
    segments give ~nothing (CG-2 cos 0.57 to exact). stage4a-plan.md §4.
  - **Stage 3E Step 2 (2026-12-31, fresh seeds 750490–497): FAIL.** At 1,000
    nodes vs A-3: G-rel + τ +0.052 (5/8, overhead 0.58 ms), C-rel + τ −0.008
    (5/8, 0.49 ms); exact SB3 +0.497 (8/8). G − C +0.06 (5/3). Learned arms
    capture ≤ 11% of SB3 headroom. Offline 18% recovery did not transfer.
    Next: theory on candidate-conditioned global LP response. stage3a-plan.md §21.
  - **Stage 3E Step 1 (2026-12-31):** relative (centred log-product)
    objective: G-rel recovers 17.9% of A-3's regret with τ (18.2%
    unrestricted), C-rel 17.4%, vs 13–14% for frozen C/G + τ; both beat their
    frozen counterparts 5/5 → offline gate PASS. Calibration much improved.
    World-model attribution NOT met (G-rel − C-rel +0.0012, 3/5, turnover
    +1.4%). Step 2 solver run awaits approval. stage3a-plan.md §19.
  - **Analyses A/B (exploratory, 2026-12-31):** A POSITIVE — overriding A-3
    only on the top 30% of predicted advantage raises net gain 2.6×
    (0.0096 → 0.0249 log units, ~14% of A-3 regret; beats random thinning
    5/5), but C does the same as G (not dynamics-specific) and predicted
    advantages are 3–6× overconfident. B NEGATIVE — cached earlier duals give a
    zero bound on ~100% of candidates (shortfall ≈ 3.0 vs gains ≈ 0.55).
    Decision table → selective intervention + relative supervision.
    stage3a-plan.md §16.
  - **Stage 3B ranking diagnostic (exploratory, 2026-12-31):** centred
    within-node error (0.18–0.20) exceeds the true spread (0.13), so shared
    calibration is not the issue. Pairwise accuracy 0.62 vs A-3 0.60. Arms
    fix 43% of A-3's wrong nodes but break 47% of its right ones (net
    +0.01). Train 15% vs report 6% recovery. G: own-row term predictable
    within node (R² 0.72), other-rows and reduced-cost terms not (R² ≤ 0) —
    candidate-specific global response is the bottleneck. stage3a-plan.md §13.
    3C on hold.
  - **Stage 3B offline (2026-12-31):** all learned arms recover only 4.5–7.8%
    of A-3's top-3 product regret (G best 7.8%, D 6.3%, C 5.9%, B 4.9%).
    Direction is learned (D 0.91 vs E 0.59 accuracy; swap test +0.98 vs
    +0.07), but G vs D only 2/5 (decomposition not isolated) and the
    turnover successor criterion FAILS (inputs-only probe beats learned
    representations). Best epochs 0–3: cross-instance overfitting; within-parent
    m error 0.21 > spread 0.13. 3C not launched pending review.
    stage3a-plan.md §12.
  - **Stage 3A features + final architecture (2026-12-31, for approval):**
    `bnb_wm/struct_features.py` (static per-instance cache) reproduces the
    stored features (rel ≤ 2.2e-7). Feature audit: 3 constant
    (rc_j, critical rows, repair) + 3 exact duplicates → 18 predictor
    features. In-solver end-to-end cost (`results/stage3/overhead.json`):
    B/C 0.36 ms, D/G 0.50–0.52 ms median (p90 ≤ 0.60), parameter-matched
    (~55k). r⁻ term nonzero on 0.054% of children → G predicts 3 terms +
    total-gain loss. Final architecture + prereg: stage3a-plan.md §10.
    No training yet.
  - **Stage 3A collection done (2026-12-31):** seeds 1600–1649 × 2,000 nodes,
    99,250 deep nodes, 595,500 children, all resolved. All integrity checks
    pass (check instances identical to plain A-3/C2SB3; decomposition error
    ≤ 1.6e-7 = LP duality tolerance; choices 100% consistent). Feature cost
    0.76 ms median in solver (> 0.5 ms target, open). Details:
    `docs/research/stage3a-plan.md` §9. No training until data review +
    architecture decision.
  - **Stage 3A (2026-12-30, preparation only; `docs/research/stage3a-plan.md`):**
    - User direction: one-step product SB as the teacher and controller.
      Learn action-conditioned directional LP-response dynamics. Deeper
      planning is suspended; the two-step regret objective is retired.
    - Data audit: no existing dataset has A-3's inputs *and* both directional
      gains for the shortlist. `latent_corr` npz are legacy-basis with no
      labels; `neartie_medium` has top-5 gains (parent basis, 19,850 nodes)
      but no inputs and is evaluation-only. Everything must be collected fresh
      (proposed medium 1600–1649, unused; about 2.5 h cloud CPU).
    - Inference benchmark (`tools/stage3_infer_bench.py`,
      `results/stage3/infer_bench.json`, 1 thread): direct B/C heads
      0.025–0.05 ms; latent transition D (6 batched) 0.06–0.23 ms; existing v3
      Transformer dynamics 5.0 ms (10× over the ≤ 0.5 ms target).
    - Draft arms A–F + oracle and 3B/3C gates in the plan. Awaiting approval;
      no collection or training started.
  - Code: A-3's deep scorer exposes its logits to the existing
    `shallow_rerank` hook; the hook acts only at depth > 3
    (`tools/latent_prop_solver.py`).
  - Priority after Stage 1 and the hard tier: the world model, i.e. learning
    the consequences of hypothetical decisions vs direct decision learning.

**009c collector-replay audit (2026-12-29, `tools/collector_basis_audit{,_analyze}.py`,
`results/latent_corr/collector_basis_audit.jsonl` + `_analysis.txt`):**
- **Setup:** the original collector (`collect_sb_product.search`, unchanged
  since `34baca7`) replayed in lockstep, legacy vs parent, along the legacy
  (recorded) tree, with the original probing order.
  - Instances: v3 training instances, easy 1200:0–5 (589 nodes) and medium
    1300:0–2 (300 nodes).
  - 0 basis rejections, no thread violations.
- **Identical between modes:**
  - SB labels: winner 100% the same, score Spearman 1.0000, max |Δ gain| 3e-8;
  - node and child LP objectives (max 3e-9; 0 mismatches);
  - primal x;
  - fractional candidate sets: 100%.
- **Differ (degenerate duals):**
  - y / rc on 41.7% of nodes;
  - basis status on 0.25% of columns;
  - model input features: `rc_norm` 7.6% of variables, any column 43.8% of
    nodes;
  - by tier: easy 62% of nodes / 11.3% of variables, medium 8% / 0.4%.
  - More frequent deeper in the tree (depth ≥ 9: 56% of nodes).
- **Frozen v3:**
  - z changes by a median 0 (max 7%); h median 0 (max 14%);
  - policy choice the same at 98.2% of nodes (easy 97.3%, medium 100%);
  - SB regret 0.195 legacy vs 0.194 parent.
- **Verdict:**
  - Labels and primal observations are unchanged, and the policy is
    practically unaffected. **No recollection or retraining is needed for the
    policy.**
  - Dual-derived inputs (rc, basis status) were history-dependent in the
    training data, mostly on easy. That is a real, measured inconsistency in
    the dynamics targets for those features, but small on medium.
  - It is not established as the cause of the negative dynamics results.

**Track B literature review (Codex, 2026-12-27, archived in
`agent-bridge/archive/2026-12-27-trackb-world-model-review/`):** recommends
keeping Track B on branching: a basis-conditioned sibling-response model
(analytical one-row tableau estimate of each child's LP gain + learned
residual, reusable for a second branching decision). PlanB&B is direct prior
art for paired latent children + tree planning, so novelty must be the
residual LP response beyond the tableau estimate and reuse of predicted
children at lower cost than probing. **Verified here:** headroom script
reproduces exactly (job 016: v3 top-5 contains an SB winner on 89.8% easy /
95.0% medium nodes; exact top-5 reranking removes ≥ 0.101 of 0.139 SB loss
on easy and ≥ 0.082 of 0.092 on medium within hybrid depth); acc5 is a 0/1
per-node indicator so the lower bound is valid; the "no infeasible child in
pure unit Set Cover" argument holds and job 016 has 0 infeasible probes.
**Not verified:** external citations (arXiv unreachable from this
environment) — PlanB&B 2511.09219, CostStart 2610.20892, Seq-BnB
2610.14835, Bayramoğlu 2604.00094 and others must be checked before use.

**Stage 1 planning diagnostics (2026-12-27, `tools/planning_diag.py`,
`results/planning_diag/medium_dev/{records.jsonl,analysis.json}`):** 300
states (10 per instance) along head_cc dives on 30 untouched medium dev
instances (seeds 750000–750029; 760000+ reserved for confirmation); head's
top-4 candidates at each state.
- **A. Continuation sensitivity.** Within-state ranking agreement of the 4
  candidates between continuation policies is weak: Spearman 0.15–0.20 for
  every pair (det vs head 0.16, det vs mean of 4 randomised 0.17, two
  randomised LP continuations with common seeds 0.15–0.17); same best action
  35–40% of the time (chance ≈ 25%). **Within-action variation (continuation
  randomness) is 3× the between-action variation** (relative variance 1.5e-4
  vs 5.1e-5; between-action std ≈ 0.7% of cost). Cross-policy regret
  0.6–1.2% vs 0.8–1.3% for a random choice.
- **B. Truncated rollout** (H real LP steps + greedy completion, judged by the
  full deterministic completion): H = 0–5 recover nothing (−13% to +3% of the
  head's regret); H = 10 recovers 23% (p = 0.04) — i.e. only when most of the
  continuation is shared with the evaluation.
- **C. Search vs planning** (best of 4 completions from the state, gap to the
  best found): 4 alternative first actions 0.88%; 4 randomised continuations
  of the SAME first action 0.79%; 4 free randomised dives 0.90%; single
  completion 1.89%. alt − same +0.09 pt (p = 0.12), alt − free −0.01 pt (p = 0.79).
→ **The ceiling test's rollout gain comes from generating several solutions
(portfolio diversity), not from identifying better first actions. Action
consequences are dominated by continuation randomness, so one-step
completion labels are mostly noise.** This explains the failure of every
learned value / dynamics / controller variant and means decision-focused
dynamics has no reliable target on this problem (Stage 2 decision:
"multiple independent dives explain most gains → prioritise efficient
solution portfolios"). Per state: head continuation 11.3 s, 4 randomised LP
2.4 s, det 0.6 s (CPU).

**Locality diagnostic for incremental graph dynamics (2026-12-27,
`tools/locality_check.py`, `results/locality/{medium,easy}.json`):** 24
LP-dive transitions per tier (3 fresh instances), child vs parent, grouped by
bipartite distance from the fixed column j (d2 = columns sharing a row with j).
| | medium | easy |
|---|---|---|
| columns within distance 2 of j | 75% | 40% |
| rows within distance 3 | 94% | — |
| LP value changes: d2 / d4+ columns | 8.7% / 9.2% | 12.9% / 12.0% |
| reduced cost changes: d2 / d4+ | 88% / 87% | 80% / 79% |
| embedding rel. change (median) d2 / d4+ | 0.13 / 0.10 | 0.20 / 0.14 |
|   structural part (new bounds, old LP) d2 / d4+ | 0.02 / 0.00 | 0.06 / 0.00 |
|   LP-induced part d2 / d4+ | 0.12 / 0.10 | 0.18 / 0.14 |
| head top-1 agreement with full re-encode: copy | 0.58 | 0.54 |
|   update only d ≤ 2 columns | 0.71 | 0.79–0.83 |
|   structural-only encoding | 0.54 | 0.71 |
| encoder time / message passing share | 252 ms / 238 ms (5 GATv2 layers ≈ 48 ms each; pool 1 ms) | 14.8 ms |
→ **Changes are not local.** At 5% density one hop reaches 75% of the
medium graph; LP re-optimisation changes reduced costs on ~87% of columns
regardless of distance, and embedding changes are almost as large far from j
as near it. The exactly computable structural change is small (0.00–0.06);
almost all change is LP-induced and global. A selective update of the d ≤ 2
neighbourhood recovers more decisions than copying (0.71 vs 0.58 top-1) but
must recompute ~75% of the graph, so it saves ≤ 25% of the encoder. **No
promising basis for incremental graph dynamics on these instances.** The
encoder cost is message passing over the full graph; speed-ups would come
from a smaller/shallower encoder or GPU, not from dynamics.

**LP-free diving audit (2026-12-27, cloud CPU, 1 thread, 3 fresh instances
per tier, medians per dive step):**
| per step | medium | easy |
|---|---|---|
| warm-started LP re-solve | 6.7 ms | 2.0 ms |
| encoder call | 251 ms | 14.8 ms |
| dynamics step (1 candidate) | 4.7 ms | 2.3 ms |
| head scoring | 1.5 ms | 0.5 ms |
| greedy cost/coverage step | 0.5 ms | 0.15 ms |
Steps per dive 39 / 27; fractional (LP) candidates 80 / 47 vs LP-free
candidates (columns covering an uncovered row) 907 / 353.
LP dependencies in the current dives: candidate set (fractional columns),
LP value feature (x_j), encoder input (LP solution features), stopping
(exact coverage check, LP-free), repair (exact, LP-free).
→ **A dynamics step costs about as much as the LP re-solve it would
replace**; all LP solves together are ~0.26 s of a ~6 s CPU medium dive
(the encoder dominates). Removing LPs also removes the strongest signal
(LP value) and grows the candidate set ~11×. LP-free diving therefore has
almost no computational saving to offer on this problem.

**Step 5c — where the medium pilot's advantage comes from (2026-12-27,
`tools/self_traj_ablate.py`, `results/self_traj/ablate_medium_s{1,2}/`):**
28 controllers retrained on the pilot's 200 shared states (inputs × labels,
plus residual corrections on head_cc, zero-initialised), 2 training seeds,
whole dives on 30 fresh medium instances.
- **Noise control:** copy+imag vs copy+noise (Gaussian, imagined-embedding
  statistics) is n.s. in 7 of 8 label/seed cells (−0.83%, p = 0.02 once).
  copy+copy is the weakest controller throughout, so most of the pilot's
  copy+imag-vs-copy+copy gap is regularisation / a weak duplicated-input
  control, not information from the dynamics model.
- **Crossed supervision:** no consistent pattern across seeds (imag ← imag
  labels vs copy ← imag labels −1.26%, p = 0.003 seed 1; +0.28% seed 2).
- **Residual controllers:** none beats head_cc (best −0.01% / −0.02%, n.s.);
  imagined vs copied residual inputs n.s. in all 4 cells (−0.62 to +0.37%).
- Every controller retrained on 200 states is worse than head_cc (+0.2 to +3.2%).
→ **The medium pilot's dynamics advantage does not survive a noise control;
dynamics does not improve the existing best controller as a residual.**
Full medium self-trajectory run on tyrone deprioritised.

**Step 5b — self-trajectory medium pilot (2026-12-27,
`results/self_traj/medium_pilot/`):** same design, 1 round × 200 shared
states (training seeds 1300), whole dives on 30 fresh medium (740100–740129).
| comparison | round 0 (step-1 ctrl) | round 1 seed A | round 1 seed B |
|---|---|---|---|
| copy+imag+x vs copy+copy+x | −0.87% (20/10, p = 0.06) | **−1.86% (23/7, p = 1e-4)** | **−2.11% (22/8, p = 3e-4)** |
| imag+x vs copy+x | −0.00% | −0.99% (19/11, p = 0.07) | −0.75% (p = 0.19) |
| imag+x vs head_cc | +1.04% | +0.71% (p = 0.28) | +1.21% (p = 0.10) |
| copy+imag+x vs head_cc | +0.58% | +0.83% (p = 0.04) | +0.40% (p = 0.36) |
Gap to best row (row sets differ by round, so compare within a round):
round 1 head 1.53%, copy+x 3.29/3.54%, imag+x 2.21/2.72%, copy+imag+x
2.35/1.92%, copy+copy+x 4.32/4.16%.
→ **With identical data, capacity and training, controllers that see
imagined states clearly beat their no-dynamics controls on medium (both
seeds, p ≤ 3e-4).** Caveats: only 200 states; the no-dynamics controllers
got worse after self-training (copy+copy+x 3.1 → 4.2–4.3%) while the
imagination arms held steady or improved — the gap may be robustness of
imagined inputs rather than a better controller; no self-trained controller
beats the deployed head_cc yet. Next: full medium run (1,000 states × 2
rounds) — needs tyrone (≈ 6 h on this CPU).

**Step 5 — self-generated trajectory supervision, easy (2026-12-27,
`tools/self_traj.py`, `results/self_traj/easy/`):** AggreVaTe/LOLS-style,
paired design (shared roll-in 70/20/10 exploration, shared states and
candidates = union of each arm's top 2, each arm continues with ITSELF),
encoder + dynamics frozen, 3 rounds × 2,004 shared states, 2 training seeds,
whole dives on 30 fresh easy instances after every round.
| imag+x vs copy+x | seed A | seed B |
|---|---|---|
| round 1 | −0.45% (p = 0.30) | −0.72% (18/7, p = 0.03) |
| round 2 | −0.27% (p = 0.48) | +0.01% (p = 0.83) |
| round 3 | −0.11% (p = 0.66) | −0.29% (p = 0.34) |
copy+imag+x vs copy+copy+x: +0.09 / −0.03, +0.51 / −0.10, +0.04 / −0.33 (all n.s.).
Pooled over all 6 trained controllers per arm (post-hoc, decided after
seeing 5/6 negative means; `pooled_eval.json`): **imag+x vs copy+x −0.35%,
better 21/30, p = 0.03**; copy+imag+x vs copy+copy+x −0.09% (p = 0.54);
imag+x vs head_cc −0.38% (p = 0.51) — not better than the deployed dive.
Dive time: imag+x 0.31 s vs copy+x 0.23 s (round 3).
→ First small positive signal for imagined inputs (easy only, post-hoc
pooled, the I2A-style arm shows nothing, no gain over the existing head).
Medium pilot running.

**Step 1b — imagination-trained controllers in whole dives (2026-12-26,
`controller_ablation.py dive`, `results/controller_ablation/dive_*.json`):**
controllers from step 1 (seed 0) in whole LP-assisted dives, refresh 2, same
candidates as training (top-8 LP + head pick), 30 medium + 30 easy test inst.
imag+x vs copy+x: medium −0.01% (16/13, p = 0.87), easy −0.14% (n.s.);
copy+imag+x vs copy+copy+x: medium −0.11% (p = 0.69), easy −0.09% (n.s.).
All new controllers are worse than head_cc on medium (+0.56 to +0.91%;
copy+x p = 0.04). → The offline null result holds end-to-end.

**Step 4 — candidate elimination (offline, `tools/elimination_check.py`,
`results/child_value/elimination_{medium,easy}.json`):** keep 2 of the head's
top-4 children, complete both. Held-out states (524 medium / 486 easy):
| selector | recall@2 med | best-of-2 regret med | recall@2 easy | regret easy |
|---|---|---|---|---|
| random pair | 0.59 | 0.49% | 0.63 | 0.51% |
| head top-2 | 0.62 | 0.42% | 0.63 | 0.50% |
| parent model | 0.58 | 0.51% | 0.64 | 0.47% |
| real-child model | 0.59 | 0.50% | 0.67 | 0.47% |
| imagined-child model | 0.59 | 0.53% | 0.66 | 0.47% |
| capacity control | 0.58 | 0.55% | 0.63 | 0.49% |
(single random pick: 1.21% / 1.37%). No model eliminates better than a
random pair (imag − ctrl −0.02 pt both tiers, n.s.; imag − head +0.11 pt
medium, p = 0.04, worse); score-gap confidence does not identify reliable
states. Head top-2 beats random on medium (−0.08 pt, p = 0.05).
**Conclusion of the dynamics ablation (steps 1–4): in LP-assisted diving
none of the tested uses of the dynamics model — state prediction, imagined
states, imagination-trained controller, counterfactual child values,
candidate elimination — shows a measurable benefit over matched controls.**
By-product: completing just the head's top 2 recovers most of the oracle's
per-step benefit (best-of-2 regret 0.42% vs 1.2% single pick) at half its
cost — a classical rollout heuristic, untested end-to-end.

**Dynamics ablation, step 2 — ceiling of one-step lookahead (2026-12-26,
`tools/ceiling_test.py`, `results/ceiling/*.json`):** whole LP-assisted dives,
CPU; medium 15 standard + 15 fresh (740100–740114), easy 30 fresh
(740000–740029). Gap to the best rule per instance:
| rule | medium (30) | time | easy (30) | time |
|---|---|---|---|---|
| LP dive | 4.08% | 0.4 s | 2.48% | 0.08 s |
| learned head (copy, refresh 2) | 2.40% | 6.3 s | 1.54% | 0.33 s |
| head shortlist 4 + exact child LP bound | 2.20% | 8.5 s | 1.49% | 0.68 s |
| head shortlist 4 + exact completion (oracle) | 0.80% | 29.8 s | 0.21% | 3.1 s |
| LP shortlist 4 + exact completion (oracle) | 0.66% | 24.2 s | 0.61% | 3.2 s |
- Exact one-step completion lookahead improves on the learned head: medium
  −1.54% (better 21/30, p = 2e-4), easy −1.28% (21/30, p = 3e-4).
- Exact child LP bound lookahead does **not** help (medium −0.17%, p = 0.81;
  easy −0.02%): the useful counterfactual signal is the child's *completion
  value*, not its LP bound.
→ **Gate passed: there is real headroom for counterfactual diving.** A
dynamics model has a possible role iff it can predict the completion value of
imagined children well enough, at a fraction of the oracle's 4–5× cost.
Caveat: the oracle is a classical rollout (pilot) heuristic; any learned
version must also beat it and repeated LP dives at equal time.

**Dynamics ablation, step 1 — controller on imagined states (2026-12-26,
`tools/controller_ablation.py`, `results/controller_ablation/{medium,easy}.json`,
data `checkpoints/ctrl_{medium,easy}.npz`):** 1,410 medium / 1,451 easy dive
states between refreshes (K ∈ {2, 4}, training seeds 1300 / 1200; roll-in 50%
head_cc, 50% LP-based), each with real / copy / imagined (v3dive2 dynamics)
embeddings, exact features and completion-cost labels for top-8 + head picks.
Same controller trained per input arm, 3 seeds, held-out instances (15 medium,
25 easy). Held-out regret of the top choice (%):
| arm | medium | easy |
|---|---|---|
| copy | 1.48 | 1.56 |
| imag | 1.55 | 1.60 |
| copy + x | 1.52 | 1.58 |
| imag + x | 1.54 | 1.62 |
| copy + imag + x | 1.50 | 1.67 |
| copy + copy + x (capacity ctrl) | 1.53 | 1.59 |
| real (fresh encoding) | 1.51 | 1.71 |
| largest LP value (no learning) | 1.46 | 1.66 |
| random choice | 1.61 | 1.66 |
All dynamics comparisons n.s. (imag+x − copy+x: +0.02 pt both tiers;
copy+imag+x − copy+copy+x: −0.03 medium / +0.04 easy; p ≥ 0.49).
**But no arm — not even a fresh encoding — is clearly better than random:
single-step completion-cost regret among the top-8 has almost no learnable
headroom (random 1.6%, worst 3.7–4.3%; 22–25% of candidates tie for best).**
→ No evidence that imagined states carry decision-relevant information, but
this offline test cannot show a representation's worth either (even real
encodings don't help). The learned head's end-to-end dive gains (vs LP
diving) are not visible in one-step regret, so one-step completion cost is a
weak proxy.

**Bug fixed 2026-12-26 — SCIP anytime trace lagged by one incumbent.**
Inside SCIP's BESTSOLFOUND event, `getPrimalbound()` still returns the
previous incumbent (verified: best solution stamped 36.5 s, event value =
previous). Runner now reads `getSolObjVal(getBestSol())`; old traces are
corrected exactly by `tools/analyze_benchmark.fix_scip_trace` (shift each
event to the next value). Final objectives, gaps and bounds were never
affected; **only SCIP's primal integral (*) was overstated** (GPU medium
0.074 → 0.036; CPU root study 0.061 → 0.026). Corrected CPU root study: PI
hybrid+learned better than SCIP 12/15 (p = 0.004), +LP4 9/15 (p = 0.12),
no-dive hybrid worse (2/15). The "PI 15/15" statements in the two CPU
entries below are superseded by these numbers.

**GPU primal study (lab job 022, 2026-12-26, `results/v3_primal/medium_gpu*.jsonl`):**
tyrone, 4 workers, GPU inference, 300 s, all rows in one batch. A = standard
15 medium (all 6 rows); B = 15 fresh medium (seeds 740100–740114, disjoint
from training; periodic rows + SCIP). 0 dive covers rejected, all incumbents
feasible. Primal gap vs best row in the batch.
| A: standard 15 | primal | proven | LB | PI | nodes |
|---|---|---|---|---|---|
| hybrid d≤6 | 3.69% | 15.18% | 54.24 | 0.047 | 7,566 |
| root LP4 (5.6 s) | 1.86% | 13.67% | 54.24 | 0.022 | 7,515 |
| root learned (1.7 s) | 1.41% | 13.32% | 54.23 | 0.016 | 7,422 |
| periodic LP | 0.98% | 13.03% | 54.17 | 0.017 | 6,888 |
| **periodic learned** | **0.61%** | **12.67%** | 54.21 | **0.012** | 7,239 |
| SCIP default | 1.68% | 17.57% | 51.72 | 0.036* | 2,084 |
- A: periodic learned vs SCIP primal better 11/15 (p = 0.03); proven gap and
  LB 15/15, PI 14/15 (p = 4e-4). Learned vs LP (root or periodic): n.s.
- B fresh: periodic learned 1.04% / LP 0.64% / SCIP 1.52% primal; vs SCIP
  9/6 and 7/8 (n.s.); proven gap and LB 15/15 for both, PI 14/15 (p ≤ 6e-4).
- **Pooled 30 (periodic rows + SCIP): periodic learned better primal than
  SCIP on 20/30 (p = 0.026), periodic LP 16/30 (p = 0.043); **Holm-adjusted
  both 0.052 → not significant after correction**; proven gap and LB better
  on 30/30 (p = 2e-9); PI better on 28/30 (learned, p = 4e-7) and 26/30 (LP,
  p = 2e-6). Pooled PI: learned 0.013, LP 0.013, SCIP 0.037*. Learned vs LP dives: tie (primal 13/12, p = 0.95).**
- On the lab GPU the learned root dive (1.7 s) is cheaper than 4 LP dives on
  the lab CPU (5.6 s).
→ **Final primal claim: with periodic diving the hybrid solver finds
solutions competitive with SCIP's (better on 20/30; promising but not
significant after Holm correction) while proving much tighter bounds on every
instance and a lower primal integral on 28/30. The learned dive is not better
than LP diving inside the solver.**

**Periodic node dives (2026-12-25, `results/v3_primal/medium_periodic.jsonl`):**
root dive + a dive from the current node every 200 nodes, capped at 10% of
elapsed time (LP: one randomised dive per trigger). Root-only rows re-run in
the same batch; SCIP and plain hybrid from the root-only study. Primal gap vs
best of all 6 rows.
| row | primal gap | proven gap | LB | PI | node dives (hits) |
|---|---|---|---|---|---|
| hybrid d≤6 | 3.56% | 14.97% | 54.34 | 0.045 | – |
| root LP4 | 1.76% | 13.40% | 54.37 | 0.019 | – |
| root learned | 1.37% | 13.09% | 54.37 | 0.015 | – |
| root LP4 + periodic LP | 0.94% | 12.79% | 54.32 | 0.013 | 41.9 / inst (20 total) |
| **root learned + periodic learned** | **0.77%** | **12.71%** | 54.29 | **0.012** | 13.3 / inst (11 total) |
| SCIP default | 1.53% | 17.34% | 51.80 | 0.066 | – |
- Periodic vs root-only: primal better 8/15 (learned, p = 0.01) and 9/15 (LP,
  p = 0.008), never worse.
- Learned vs LP at equal dive-time share: n.s. (primal 8/6, p = 0.64).
- **Periodic learned vs SCIP: primal better 11/15, worse 4 (p = 0.11, n.s.);
  proven gap and primal integral better 15/15 (p = 6e-5).**
- 0 dive covers rejected; all incumbents feasible. The learned dive slightly
  overshoots its 10% cap (31 s mean; the cap is checked before each dive).

**Root diving inside the hybrid solver vs SCIP (2026-12-25,
`results/v3_primal/medium.jsonl`, group `primal`):** 15 medium instances,
300 s, one run on the cloud CPU (4 workers; v3 joint checkpoint, CPU
inference). Root dive once after rounding; every dive cover independently
checked (0 rejected); all incumbents feasible. Primal gap vs best of the 4 rows.
| row | primal gap | proven gap | mean LB | primal integral | SGM nodes |
|---|---|---|---|---|---|
| hybrid d≤6 | 3.06% | 14.97% | 54.34 | 0.040 | 8,607 |
| + 4 LP dives (1.5 s) | 1.31% | 13.50% | 54.33 | 0.015 | 8,504 |
| **+ learned dive (3.3 s)** | **0.88%** | **13.16%** | 54.33 | **0.010** | 8,499 |
| SCIP default | 1.04% | 17.34% | 51.80 | 0.061 | 2,301 |
- vs SCIP, learned-dive hybrid: primal better 7/15, worse 8 (p = 0.76, tie);
  proven gap better 15/15 (p = 6e-5); primal integral better 15/15
  (p = 6e-5); higher LB 15/15. LP4 hybrid: same picture (primal 7/15, PI 15/15).
- Learned vs LP4 dive: better on 10/15 for primal gap and PI, n.s. (p = 0.27 / 0.36).
- Both dives vs no dive: primal, PI, proven gap all significant (p ≤ 0.004).
→ **With a root dive, the hybrid matches SCIP's incumbents at 300 s and
beats SCIP on proven gap, lower bound and primal integral on every
instance.** The learned dive is not yet significantly better than 4 LP dives.
Caveat: SCIP's primal integral starts at its first incumbent (event trace);
ours includes the root dive's time.

**vs SCIP on the same instances (2026-12-25, SCIP default, single thread,
300 s, cloud CPU, `results/v3_branching/{easy,medium}_scip.jsonl`):**
- Easy (30, seeds 0/2/3): SCIP solves all, SGM 7.7 s; our PC-0 0.96×;
  v3 policy 0.84× (21/30); **hybrid d ≤ 3 0.47×, faster than SCIP on 30/30
  (p = 2e-9)**, d ≤ 6 0.53× (30/30). Identical optimal objectives.
- Medium (15): nobody closes an instance. Primal gap to the best solution
  of any solver: **SCIP 0.20%** vs ours 2.3–2.6% (SCIP better on 12–14/15).
  Proven gap: SCIP 17.03%; **v3 policy 15.55% (better on 13/15, p = 0.005),
  hybrid d ≤ 6 15.29% (11/15, p = 0.01)**; every one of our rows proves a
  higher lower bound than SCIP on 15/15.
- Caveats: our solver's runs and SCIP's ran at different times on the same
  cloud machine type, 4 parallel workers each; SCIP uses its default
  presolve / cuts / heuristics.
→ **Proof side beats SCIP (time to optimality on easy, bounds on medium);
solution quality on medium is SCIP's strength.** Natural fix: use the
completion-cost learned dive (better than SCIP's incumbent on 9/15 medium
instances on its own) as the primal heuristic inside the hybrid solver.

**Dive-trained dynamics (lab job 021 + re-test, 2026-12-25,
`results/imagined_dive/*_cc_dive2.*`, `horizon_medium_dive2.*`):** v3
dynamics fine-tuned on corrected dive paths + branching paths (encoder
frozen; one-step latent MSE 0.0037 → 0.0021). Transition accuracy along
medium dives improves clearly (global z rel 0.02–0.11 vs 0.11–0.29 for v3;
per-variable h rel 0.37–0.70 vs 0.46–0.91), and fully imagined dives improve
(easy 11.4% → 7.6%, medium 17.2% → 14.3%), but **decision agreement with the
real state stays at the copy level** (ρ 0.81 vs 0.80 at t = 1, 0.55 vs 0.57 at
t = 16) and imagination still does not beat copying: imagine − copy (refresh
every 2) easy −0.36 pt [−0.89, +0.15] (n.s.), medium **+1.52 pt [+0.68,
+2.39] (p = 0.004)**. → Better embeddings ≠ better decisions; dynamics needs
decision-aware training (preserve the head's ranking), not just more
accurate reconstruction.

**Dynamics as a training auxiliary — final (lab jobs 018–020, 2026-12-25):**
two from-scratch runs, identical except for 0.5·L_dyn: val policy acc 0.311
(with) vs 0.314 (without). Fresh-node SB loss: with − Phase 1 −0.003
[−0.011, 0.003]; without − with +0.003 [−0.005, 0.017] (n.s.). **No
measurable benefit of the dynamics loss for the policy.**

**GPU equal-time dive test (lab job 020b, `results/imagined_dive/equal_time_*`):**
learned dive (completion-cost head, GPU encodings refreshed every 2 / 4
steps, copy between) vs LP dives on the lab CPU given the same wall-clock
time per instance (deterministic, then randomised top-3 restarts, best kept).
| set | learned r2: better/worse, rel. cost, p | learned r4 |
|---|---|---|
| medium fresh (30, seeds 740100+) | **20/9, −1.35%, p = 0.002** | 18/11, −0.90%, p = 0.05 |
| medium standard (15) | 9/6, −1.87%, p = 0.08 | 8/7, −1.61%, p = 0.17 |
| easy fresh (30) | 13/14, −0.03%, n.s. | **18/9, −0.95%, p = 0.01** |
Times on the lab: learned r2 3.3 s (medium) / 0.17 s (easy); one LP dive took
2.5 s on medium there (0.4 s in the cloud: the shared lab CPU is slower /
contended) — both methods ran in the same process, so the comparison is fair
on that machine, but absolute times are machine-dependent. Best of 4 LP dives
(about 3× the learned time) is still slightly better (medium fresh 63.49 vs
63.71). **At equal time on the GPU machine the learned dive finds cheaper
covers than LP diving on medium.**

**Completion-cost ranking head (2026-12-24, `tools/imagined_dive.py
collect_cc / train_cc`, `results/imagined_dive/*_cc.*`, `head_cc.pt`):**
labels = final repaired cover cost after fixing each of the top-8 candidates
and completing with LP diving (2,501 easy + 1,159 medium states from 160
training instances); cost-weighted pairwise ranking within each state.
Gap to SCIP (easy optimal; medium 120 s incumbent, negative = better):
| dive | easy | medium |
|---|---|---|
| LP dive k = 1 | 2.78% | 1.69% |
| root embeddings only | 4.17% | 6.30% |
| re-encode every step | 1.62% | 0.68% |
| copy, refresh every 2 | **1.61%** | **−0.29%** |
| imagine, refresh every 2 | 1.82% | 1.80% |
| copy, refresh every 4 | 1.82% | −0.05% |
| imagine, refresh every 4 | 2.31% | 2.15% |
Paired vs LP diving: easy copy_r2 −1.16 pt [−1.86, −0.45] (p = 0.004, 18/30);
medium copy_r2 −1.98 pt [−3.65, −0.44] (p = 0.08, 9/15) — beats SCIP's
120 s incumbent on 9/15 medium instances (LP dive: 4/15). **Correction (2026-12-25): against SCIP's 300 s incumbents (same 15 instances, `results/v3_branching/medium_scip.jsonl`) the learned dive is better on 6/15 (LP dive 3/15); the 9/15 compared with the 120 s labelling run.** **The new head improves medium diving**
(re-encoded 5.09% → 0.68%). The amount of training data, state sampling
and candidate selection also changed. The loss alone was not isolated.
**Dynamics still hurts:** imagine − copy +2.09 pt [+1.08, +3.21] (r2) and
+2.20 pt (r4) on medium, n.s. worse on easy. Copy dives cost 2.8–4.9 s on
CPU vs 0.36 s for LP diving. GPU timing is unmeasured.

**[Independent CPU comparison](research/completion-cost-validation.md) (2026-12-24).**
30 easy and 30 medium instances, seeds 740000–740029 and 740100–740129,
index 0, frozen v3, refresh every two steps. Relative cover costs, no SCIP
reference on these seeds. Completion / copy beat one LP dive by 0.75% on
easy and 1.39% on medium on average. On medium it beat membership / copy
on 27/30 (mean −5.15%). Imagining increased medium cost by 0.93% vs copying.
A deterministic LP dive plus three randomized dives took 1.76 s in total
vs 6.03 s for completion / copy. The learned dive cost 0.78% more on
average than the best of four on medium (95% paired interval −0.13 to +1.64%).
These are fixed numbers of attempts. Training seed manifests are missing.

**Copy-vs-imagine control (2026-12-24, Codex P0; `results/imagined_dive/*_copy_control.*`):**
same refresh schedule (real encoding every K steps), in between either
reuse the last real embeddings (copy, no dynamics) or imagine them:
| | easy imagine / copy | medium imagine / copy |
|---|---|---|
| K = 2 | 1.52% / 1.98% (Δ −0.46, p = 0.34) | 4.30% / 5.87% (Δ −1.57, p = 0.21) |
| K = 4 | 3.11% / **1.68%** (Δ +1.43, p = 0.004) | 4.51% / 5.10% (Δ −0.59, p = 0.56) |
**No reliable gain from dynamics on these dives.** Paired mean gap
differences in percentage points (imagine minus copy, negative favors
imagination). Intervals are exploratory 95% percentile bootstraps over
paired instances, 20,000 resamples per row using NumPy default_rng(0).
W/T/L counts use a tolerance of 1e-8 percentage points.

| Tier | K | W/T/L for imagination | Mean difference [interval] |
|---|---:|---:|---:|
| Easy | 2 | 14/4/12 | −0.46 [−1.27, +0.26] |
| Easy | 4 | 7/3/20 | +1.43 [+0.60, +2.29] |
| Medium | 2 | 9/0/6 | −1.57 [−3.25, +0.02] |
| Medium | 4 | 7/0/8 | −0.59 [−1.93, +0.68] |

At K = 2 the data allow improvement and harm. They cannot attribute the
entire 1.52% easy result to the refresh schedule. At K = 4 on easy,
imagining worsened the gap. Reusing embeddings between refreshes on
steps 0, 4, 8, … produced a similar mean gap to full re-encoding
(1.68% vs 1.69%, paired difference −0.016 points [−0.75, +0.79]) with
5.8 vs 21.6 mean encoder calls. Equivalence remains untested. Copy K = 4
took 0.219 s vs 0.065 s for LP diving in the easy control run. On
medium all membership-head dives had larger mean gaps and longer mean times
than LP diving. The head is now tracked at `results/imagined_dive/head.pt`.
Repeat the matched comparison after 021 before making a deployment claim.

**Model-free diving baselines (2026-12-23, `tools/dive_baselines.py`,
`results/dive_baselines/`, CPU):** first-solution primal gap to SCIP
(easy: optimal ref, 60 s; medium: 120 s incumbent), same exact repair:
| method | easy gap / time / LPs | medium gap / time / LPs |
|---|---|---|
| greedy | 9.87% / 0.003 s / 0 | 7.30% / 0.016 s / 0 |
| root rounding | 6.37% / 0.011 s / 1 | 6.28% / 0.079 s / 1 |
| LP dive k = 1 | **2.78%** / 0.065 s / 26.5 | **1.69%** / 0.37 s / 39.9 |
| LP dive k = 4 | 3.17% / 0.027 s / 7.7 | 3.66% / 0.18 s / 11.3 |
| LP dive k = 16 | 6.06% / 0.016 s / 3.0 | 5.36% / 0.12 s / 4.0 |
Reading: a full LP dive costs < 0.4 s on medium (≈ 9 ms per LP), cheaper
than one CPU encoder call per step. **Imagined diving cannot win on time
here; it must win on decision quality** (beat k = 1 at similar cost, or k = 4
at its cost using one root encoding + dynamics-only steps). Skipping LPs
alone (k = 4, 16) costs 1.9–3.7 pt of gap on medium.

**Dynamics-loss ablation on the old labels (lab job 010, recovered
2026-12-23):** identical Phase-4 settings (easy + medium, batch 16, 10 epochs,
from the same phase3_best), with vs without 0.5·L_dyn. Val policy accuracy
on the stored labels: **joint 0.396 vs no-dyn 0.386** (+1.0 pt, single seed).
Held-out dynamics fit: joint z error 0.64× copy, no-dyn **12.2×** (the
encoder drifts away from the frozen dynamics without L_dyn; per-variable
error 0.026 vs 13.9). Supports "the dynamics objective keeps the encoder and
transition model aligned and slightly helps the policy", but the labels are
the flawed stored scores → the decisive version is v3 jobs 014 vs 015.

**Linear-space re-score of the 99 saved parents (2026-12-14,
`tools/rescore_linear.py`, `results/lookahead_scoring/rescore_linear.md`):**
size (S) and cost-to-go (C) heads of joint v2 on real and imagined children,
aggregated as log-sum (current, = product of sizes), linear sum
−(N⁻+N⁺) (tree backup), calibrated linear, and worst child. **No variant beats
the policy** (19.94): S_real log 22.0 → linear 24.0; C_real 22.0 → 24.4;
imagined 25.8–26.4; max-child 19.3–19.7 (CI ±12). Cause: the heads are
calibrated *across* children (ρ with true log1p work +0.70, means 2.7 vs 2.7)
but blind *within* a parent (ρ +0.03 real, +0.13 imagined). The log-space bug
is real but not the bottleneck; same between-node-variance problem as the
bound heads. → within-parent work targets (ranking loss on matched subtree
counts, Codex fix #3) on the product-SB data are required before any
backup/λ-return scheme can help. (Wilcoxon p-values ignore instance
clustering; use the bootstrap CIs.)

**Fresh strong-branching evaluation (Codex, 2026-12-12,
`tools/sb_imitation_eval.py`, `results/sb_eval/`,
`agent-bridge/archive/2026-12-12-ablation-suite/report.md`):** 293 easy /
80 medium nodes on fresh seeds, full product-SB over all fractional candidates.
SB loss (1 − SB(pick)/max SB, lower better): MF 0.661 / 0.576; old phase4
0.959 / 0.969; heads v2 0.983 / 0.993; joint v2 0.952 / 0.971 (random 0.81).
Raw policies have **negative** within-node Spearman with SB (−0.15 … −0.47),
acc@1 ≈ 0. Reranking MF's top 5 with joint v2: 0.418 / 0.321 (replicated on
20 new easy instances, Holm p = 0.00012; medium not significant; not better
than "highest cost among MF top 5").
**Diagnosis (Claude, verified on the same records):** every policy's argmax
has fractionality 0.02–0.05 (SB winner 0.39, MF 0.49) — the policy learned
to pick **near-integral variables**. Solver features match training-data
feature means (not a layout bug). Suspect: the HiGHS collector's stored SB
scores (collector script missing) reward one-sided gains (sum/max) rather
than the product → this would also explain why the deployed rows needed the
80 % MF blend. Audit queued (lab job 009b, `tools/label_audit.py`).
**Label audit (lab job 009b, 2026-12-12, `results/jobs/009b-label-audit/`):**
stored HiGHS labels are not near-integral (label fractionality 0.28 / 0.40 /
0.36 easy/medium/hard), but the **stored SB scores are anti-correlated with
fractionality within a node** (Spearman −0.31 / −0.15 / −0.28) and very flat
(max/median ≈ 1.75), whereas true product SB gives +0.70 (Codex pilot) and the
Ecole/SCIP data +0.14. The policy is trained with soft KL on the whole stored
score vector → learns that anti-fractional order → near-integral picks. The
stored scores are not product SB; their formula is unrecoverable (collector
missing). **All checkpoints so far imitate this label.**
**Pair correction at scale (lab job 009, 30,583 train / 3,836 test nodes,
targets = stored SB):** no gain — pair linear Δρ −0.067, MLP −0.016;
parent-only equally bad; shuffled ±0. Inconclusive for lookahead given the
labels; redo on product-SB data if needed.
**Full-solver easy benchmark, raw policy (2026-12-12, CPU, `results/v3/`):**
30 instances, 300 s: PC solves 100% (SGM 1,455 nodes, 6.5 s); joint-v2 raw
policy 67% (4,638 nodes, 100.5 s); old raw policy 60% (5,416, 141.8 s); both
far worse than PC (p < 1e-6), joint vs old n.s. — consistent with the
label diagnosis (policy imitates an anti-fractional score).
**Product-SB collector (Codex, `tools/collect_sb_product.py`, archived report):**
features captured from the solver's own `_encode` (round-trip logits exact),
labels = product SB (pilot: winner fractionality 0.375 / 0.333, ρ(SB, frac)
+0.70 / +0.86). Lab job 009c collects ~800 easy × 150 + 120 medium × 100
nodes (~10 h, CPU). Job 010 (no-dyn ablation on old labels) moved to
`jobs/drafts/` — redo on the new data.
Implication: **retrain the policy on product-SB labels** (fresh collection
with our HiGHS SB, e.g. built on `sb_imitation_eval.py`); job 009's raw-policy
shortlist is affected.

**Next decision after a fixing (2026-12-21, [review and calculation](research/algorithmic-reasoning-child-decisions.md)).**
Saved product-SB prefixes at `dfcf33e`, 20 easy (seed 1000) and 5 medium (seed 1100).
The parent list minus the chosen column retained a child winner on 344/345
edges. The parent's runner-up won on 98/345. Both children were expanded
for 103 parents, with disjoint winner sets on 94. These are descriptive
expert labels, with no measurement of model accuracy or solver speed.

**Graph locality ([analysis](research/graph-locality-and-cut-generation.md), 2026-12-21).**
Of 103 matched sibling pairs in the same pilot, the next SB winner was a
remaining parent candidate sharing a tight row with the chosen variable
in 39 down vs 8 up children. Restricting both rankings to candidates common
to parent and both children gave 33 vs 8. This motivates a directional
feature for the one-step check, with no hard neighborhood restriction.

**Learned cut-mode choice (2026-12-11, `tools/cut_policy.py`,
`results/cut_policy/`):** 330 easy instances (train seeds 10–29 = 200, test
seeds 0, 2, 3, 30–39 = 130), each solved under none / none_b (exact repeat) /
zh_r2 (2 root rounds) / zh_root (10) / zh_tree; root features (two zero-half
rounds, fractionality, greedy-incumbent gap; 0.03 s) → ridge per mode, λ by
leave-one-seed-out CV. Test SGM time ratio vs none [95% CI]:
| policy | ratio |
|---|---|
| zh_r2 / zh_root / zh_tree | 1.03 [0.97, 1.09] / 1.06 [1.00, 1.14] / 1.30 [1.23, 1.37] |
| learned ridge | 1.03 [0.99, 1.08] |
| threshold rule on round-1 gain | 1.02 |
| per-instance oracle (4 modes) | **0.83** [0.80, 0.87] |
| timing-noise oracle (none vs none_b) | 0.99 |
Reading: (1) on 130 test instances root zero-half is **not** time-neutral
(1.06; the 0.97 on the 30-instance set was within noise) though it still cuts
nodes (−25% SGM; 85/330 instances get *larger* trees). (2) The 17% oracle
headroom is real w.r.t. timing noise (1%) but **no root feature predicts it**
(all |Spearman| ≤ 0.16) → much of it is likely tree-search performance
variability (cuts change LP solutions → different PC branching path), which
the exact-repeat control does not capture. (3) Benefit grows with difficulty:
on instances where none takes > 10 s, zh_root is 0.96× time (nodes 0.72×),
zh_r2 0.94×; on < 10 s instances cuts cost 4–13%. → next: a *dynamic*
decision (add globally valid cuts once the tree proves hard, e.g. after K
nodes), and a variability control (none with perturbed tie-breaking).

**Real-child dynamics check (2026-12-11, CPU, `tools/real_child_check.py`,
`results/real_child/easy.json`):** 49 parent nodes (depth 2–10) on 10 easy
instances (seed 0), deployed MF-blend top-5 shortlist, judged by subtree work
(nodes with LP < optimum under MF branching; no censoring). Mean regret vs.
the work-best candidate (lower is better):
| method | phase 3 best | phase 4 final |
|---|---|---|
| policy alone | 24.9 | 30.0 |
| score on imagined children | 29.2 | 40.0 |
| same score on real children | 21.0 | 29.1 |
| most-fractional | 37.9 | 37.9 |
| strong-branching oracle | 18.0 | 18.0 |
Paired bootstrap (95%): policy beats MF on both checkpoints (−12.9
[−26.7, −1.0]; −7.8 [−13.8, −2.2]). Imagined vs. policy: +4.3 [−9.2, 17.8] /
+9.9 [−0.5, 20.9]; real vs. policy: −3.9 [−17.1, 8.2] / −1.0 [−20.0, 13.5].
Within-node Spearman(score, −work): SB 0.43, phase-4 policy 0.23, phase-4
real-child score −0.12, phase-4 imagined −0.07, MF −0.02.
Reading: **even with real children the current score does not rank
candidates by work** → the score / its training targets are the first
bottleneck (consistent with training flaw 2), not only the transition. The
learned policy itself carries signal (beats MF). Headroom exists (SB oracle
regret 18 vs. policy 25–30). Phase 4's real-child score is worse than phase 3's
(weak evidence for encoder drift, flaw 1). Small sample: one seed, easy tier.

**Child-outcome heads (2026-12-11, CPU, `tools/child_outcomes.py`,
`results/child_outcomes/`):** frozen phase-3 encoder + dynamics; new MLP heads
trained on log(1 + child subtree work) from 304 train / 80 val parent nodes
(seeds 10–17, 3,040 child rows); test = 75 parents on seed 0. Mean regret
(lower better) and difference vs. policy with 95% bootstrap CI:
| method | regret | vs. policy |
|---|---|---|
| policy | 25.5 | — |
| most-fractional | 25.8 | +0.3 [−12.4, 9.8] |
| D: direct directional head (no dynamics) | 26.1 | +0.6 [−2.5, 4.0] |
| C on real children | 24.7 | −0.8 [−5.7, 4.9] |
| C on imagined children | 21.2 | −4.3 [−19.1, 5.9] |
| strong-branching oracle | 11.0 | −14.5 [−30.9, −2.5] |
Reading: retrained heads do **not** yet beat the policy significantly
(validation Huber on log-work: D 0.99, C 0.65 → work is hard to predict from
these features with ~3k rows). Headroom is real (SB oracle). Next: train on
child LP-bound gain (cheaper, less noisy, SB-like signal), more data via the
lab runner, and fine-tune the encoder rather than freezing it.

**Rollout-depth ablation (10 medium, seed 0):** K = 1/2/3 no better than the
policy; K = 3 significantly worse (p = 0.027). Not shown in report or deck
(user's choice).

**Positives to lead with:**
- Neural-Best beats imitation on proven gap on 29/30 medium and 15/15 hard
  instances (Wilcoxon p ≤ 1e-4).
- Hard tier: Neural-Best primal gap 1.69% beats SCIP (2.82 / 2.07%) and all
  SB variants (1.79–2.86%); proven gap within 0.1 pt of PC-0;
  primal integral matches SB-1.
- Every returned solution independently verified feasible; no uncertified prune.

**Not yet run:** easy tier; `tools/dynamics_check.py`; equal-node analysis.
Raw JSONL results live only on the user's server (`results/rebuttal/`) —
ask for them to be committed (`git add -f`) for per-run plots/analysis.

**Seed manifest (instance = `tools/run_benchmark.instance(tier, seed, idx)`):**
| use | easy seeds | medium seeds |
|---|---|---|
| v3 encoder/policy training data (job 009c) | 1200–1239 × idx 0–19 | 1300–1311 × idx 0–9 |
| membership dive head (`head.pt`) | 1200–1204 × 0–9 | 1300–1302 × 0–9 |
| completion-cost head (`head_cc.pt`) | 1200–1209 × 0–9 | 1300–1305 × 0–9 |
| dive-path collector (job 021) | 1400–1429 × 0–9 | 1500–1509 × 0–9 |
| product-SB pilot (Codex) | 1000 × 0–19 | 1100 × 0–4 |
| solver / dive evaluation | 0, 2, 3 × 0–9 | 0, 2, 3 × 0–4 |
| fresh branching replication | 50–52 × 0–9 | – |
| fresh-node SB evaluation | 100–104, 200–201 | 100–101 |
| Codex completion-cost validation | 740000–740029 × 0 | 740100–740129 × 0 |
All evaluation seeds are disjoint from all training seeds. (Seed 1 = old dev seed.)

- **Write-up (2026-12-26):** All pending markers filled (2026-12-25). 2026-12-26: report §"The complete solver against SCIP" (Table `tab:vs-scip`, `paper/fig_primal_vs_scip.pdf` from `paper/make_primal_plot.py`), abstract/contributions/conclusion updated; Holm-adjusted p = 0.052 for final solutions stated as not conclusive. Deck: new slides 22–24 (v3 + hybrid, complete solver vs SCIP, component attribution), Key Findings / Conclusion / Next Steps / Future Scope rewritten.

## 3. The evaluation bug (fixed)

HiGHS `time_limit` is checked against a run clock that is cumulative over all
`run()` calls on one `Highs` object. Commit `7ea7822` passed the remaining
wall time as each LP's limit, so late LPs returned "time limit", were treated
as infeasible and pruned, the queue drained, and neural rows showed false
"100% complete". Fixed in `lp_backend.py` (limit offset by `getRunTime()`,
`LPResult.status`, cold retry), with pruning only on certified infeasibility
and "optimal" only when no open/unresolved node remains. Tests:
`tests/test_lp_status.py`.

## 4. Known issues

- **Warm basis never applied (found 2026-12-29; FIXED 2026-12-29, see the three-way diagnostic entry).**
  - **Cause:** `bnb_wm/solver/lp_backend.py:300` calls
    `h.setBasis(list(col), list(row))`. highspy only accepts a `HighsBasis`
    object, so this raises a TypeError, which `except: pass` swallows. The same
    pattern sits in the old `bnb_solver.py:549`.
  - **Main LP:** every node LP starts from the persistent HiGHS state, i.e. the
    previously solved node (best-first, often unrelated), not the parent basis.
  - **Speculative probes:** `clearSolver()` makes them pure cold solves (the
    smoke test shows h1 = h2 = h3 exactly).
  - **Correctness:** unaffected. LP optima are exact, and pruning and
    certification are unchanged.
  - **Affected:** LP work and wall time of every arm (PC-0, hybrid, A-3, SB
    baselines). SCIP is not affected.
  - **Docs:** "warm-started from the parent basis" (`neural_bnb.py` docstring,
    docs) is false.
  - **Fix needs a deliberate decision:** build a `highspy.HighsBasis` and set
    `col_status`/`row_status` with the `HighsBasisStatus` enums. It would change
    every arm's trajectory and timing, so all timed results would need
    re-running for consistency.
  - **v3 training data was affected** (correction, 2026-12-29; traced by
    Codex, verified here with `git show`). This corrects my earlier
    in-session statement that phases 1–4 used Ecole/SCIP data.
    - Job 009c (commit `34baca7`) collected `data/sb_product` with
      `tools/collect_sb_product.py`. Its SB probes (`label`) and child solves
      pass `node.basis` through the broken `LPBackend`.
    - Jobs 012/013/014 (`scripts/retrain_v3.sh`) train v3 on that data.
    - So every v3 phase was trained on legacy-basis data: each probe started
      from the previous probe's state, each child from the previous child's.
    - This does not by itself invalidate the checkpoint. See the
      collector-replay audit (`tools/collector_basis_audit{,_analyze}.py`).

The MTech report and deck still need the PC-0 label correction for the
historical solver rows. Keep the raw records and node-level MF labels intact.

**Rollout target mismatch (2026-12-14).** The reward head predicts changes in
normalized bound progress and the terminal value head predicts progress already
achieved. The work heads predict log counts, so their sums can reverse rankings
by total work. These are design risks, not established causes of the measured
regret. See the [derivation and controls](research/tree-value-backups.md).

**Historical training flaws in the old phase 4.**
*Fixed in code 2026-12-11, joint v2 results in §2* (`tests/test_train_joint.py`): Phase 4
freezes encoder + dynamics unless `--phase4_dyn` (then adds 0.5·L_dyn from raw
path batches); the parent-equality value-consistency term is removed; Phase 3
honours `--phase3_train_encoder`; `train_highs.py` `strict=` crash fixed.
1. `Trainer.train_joint` (Phase 4) unfreezes everything incl. the encoder but
   has **no dynamics loss** (`p + 0.5v + 0.1i + 0.1 v_consist + 0.3s + 0.5c`),
   so the encoder drifts away from the latents Phase 3 dynamics learned. The
   paper's objective includes `0.5 L_dyn`.
2. `v_consist = mse(V(z_pred), V(z_parent).detach())` with no direction or
   history: trains the imagined child's value to equal the parent's, erasing
   the differences rollout needs to rank candidates.

**Data / benchmark issues (from `docs/COMPLETION_REVIEW.md`; fix before the
GPU retrain):**
- Ecole collector `_root_cover_matrix` rebuilds A from Ecole's normalised
  coefficients with every RHS = 1 → wrong system → invalid Gomory cuts and cut
  labels (a cut requiring ≥ 4.0 was violated by a feasible point at −15.77).
  `tests/test_collection.py::test_root_gomory_cuts_are_valid` generates zero
  cuts, so its assertion never runs. Does not affect reported results (solver
  builds its pool from the true A; deployed cut rule is parameter-free).
- Feature layout: the Ecole collector stores raw Ecole features but
  `TransitionDataset` / `_frac_mask_from_features` read column 14 with the
  HiGHS convention (71 vs. 56 fractional on one node; SCIP says 56). Matters
  because retrain data must come from the Ecole collector (HiGHS one missing).
- Latent-cache path splits individual paths, not instances (siblings leak into
  validation); cache reuse ignores encoder weights.
- `--phase3_train_encoder` enables encoder grads, then `train_dynamics`
  freezes them again. Optional GNN gradient checkpointing gives wrong
  gradients (loop-variable capture); default off — don't use it.
- `tools/run_benchmark.py` resumes on (tier, seed, idx, row) only — a run with
  a different budget/checkpoint/code silently reuses old records and rewrites
  metadata. `analyze_benchmark.py` merges on the same key and can mark a
  contradictory bound/incumbent pair "certified". `incumbent_check` has no
  [0, 1] bound check.
- Historical policy and MF-blend timings include unused dynamics history.
  Fixed in `462d79a`. Rebenchmark on target hardware before claiming speedup.
- README still claims 100% completion.

**Bugs:**
- `scripts/train_highs.py` calls `load_weights_only(..., strict=False)` (also
  `scripts/prebuild_latent_cache.py`) but the function has no `strict`
  parameter → crash. So the committed script is not what produced the checkpoint.
- `neural_bnb._cut_beam` (~line 776) unpacks 3 values from `dynamics_step`,
  which returns 2 → crash in `cut_mode="latent"` (unused in reported rows).
- `bnb_wm/solver/bnb_solver.py` (old solver, still imported by
  `evaluate/ablation.py`, `smoke_test.py`, several scripts/tools): treats any
  non-feasible LP status as infeasible, counts child LPs as nodes (~3× counts),
  rebuilds every LP row by row. Never mix its numbers with the corrected harness.
- `tests/test_dataset.py`: 2 failures (KeyError `depths`). `gnn_smoke_test.py`
  fails ("step_full h shape") when collected by plain `pytest`.
- `rebuttal_runs.sh` git-clean check passes silently in a non-git folder.

**Reproducibility gaps:**
- `phase4_final.pt` has a split `var_dynamics` layout (`W_h/W_z/W_a/out`) and a
  trained `dynamics.h_cons_proj` (max |w| 0.153) that exist in no committed
  code. The loader converts the split layout exactly and drops `h_cons_proj`
  (affects rollout rows only). Origin never found.
- `collect_highs.py` (collector of the HiGHS-layout training data) is
  referenced but missing from the repo.
- `train_highs.py` hard-codes seed 42; results used `phase4_final.pt`
  (last epoch), not `phase4_best.pt`.

**Paper ↔ code mismatches** (documented in the report):
- Neural-Best = rollout depth 1 + MF blend 0.2 + size weight 1 + attention
  cuts; "Rollout" row = depth 3; all rows use best-bound node selection.
- Cut scorer is parameter-free attention blended with violation rank, up to
  10 cuts/node, depth ≤ 20 — not Eq. 21. Rollout picks argmax of the rollout
  score; Eq. 18 blending is not implemented.
- PolicyHead computes `v(W_q z ⊙ tanh(W_k h + W_z z))`, not Eq. 15;
  IntegralityHead gets raw (not normalised) depth / n_frac; training frac
  threshold 0.05 vs. solver 1e-4. Rollout keeps the root's fractional mask in
  imagined states.

## 5. Decisions

- **Code prep for the two backup tracks (2026-12-23, no lab jobs):**
  `ClassicalBnBSolver(branch_rule="mf")` = genuine most-fractional (rows
  `mf_true`, `pc0`; old `mf` kept = PC-0); `NeuralBnBSolver` no longer computes
  dynamics history that nothing reads (policy / hybrid / MF with best-bound
  order; results identical, tested); `branch_mode="hybrid"` = neural policy to
  depth `neural_max_depth`, PC-0 with no encoder call below (rows
  `hybrid_d0/d3/d6`, group `branching`); `tools/dive_baselines.py` =
  model-free primal baselines (greedy, root rounding, LP diving k = 1/4/16,
  same exact repair). Tests: `tests/test_branch_rules.py`.

- **Local-bound features (2026-12-21):** the encoder never saw a node's
  fixings (variable feature cols 17/18 were constant 0/1). New models carry
  `encoder.bound_features = 1` and get the node's lb/ub in cols 17/18;
  checkpoints saved before this load with 0 and stay bit-identical. The
  product-SB collector records the new layout (protocol 2), so all v3 data and
  models use it. Architecture decisions: `docs/research/architecture-review-2026-12-21.md`.

- Continue the project; no withdrawal. Honest results, constructive framing.
- No retraining was possible before the report deadline; retraining is now the
  first step of the next phase.
- Cut selection is de-emphasised (the deployed rule had no measurable effect
  on the root pool). The cut-opportunity check (§2) found no headroom, so
  learned cut selection *on the current pool* has no headroom.
- **Cutting planes stay central (user decision, 2026-12-09).** Direction: stronger
  Set Cover cuts (zero-half first), multi-round / in-tree separation, and a
  learned *cut-or-branch / how-much-to-cut* decision for the world model.
  Literature + design from Codex: `agent-bridge/archive/2026-12-09-setcover-cuts/report.md`
  and `docs/research/decision-relevant-dynamics.md` (verified: zero-half
  validity and violation formula, Set Cover completion lemma, 2ε regret
  bound; paper numbers such as NeuralCut Table 1 still to be checked).
- **Cut design (2026-12-11):** (1) original-row zero-half separator, bounded
  heuristic, root first, with an exact MIP separator as an offline reference;
  (2) learned decision = "one more separation round vs. resume branching",
  judged by verified lower-bound progress over a fixed time horizon; must beat
  a fixed round cap + marginal-gain stall rule and a direct action-value
  predictor; (3) cut actions are typed (row coefficients/RHS/scope or
  separator + budget), not branch-style embeddings; (4) candidate second
  family for a cut claim: binary packing (verify NeuralCut Table 1 first).
- **Lab PC runner live (2026-12-11):** `scripts/lab_runner.sh` in
  `/media/.../varun/cutworld` (git clone, env `varun`, GPU 1, push via
  fine-grained token in `varun/.cutworld_keys`). Queue jobs in `jobs/queue/`;
  results come back under `results/jobs/<job>/`. `tmux` is not installed —
  run it with `nohup`. Job 001 passed; phase 3/4 checkpoints are now in the
  repo (`checkpoints/highs_retrain/`). `pytest` missing in env `varun`.
- Each component must earn its place (2026-12-09): dynamics if predicted
  children improve a *later* decision and pay for inference time; cuts if the
  pool has spread, a selector can find it, and the gain survives the budget.
- Codex is used for reviews/research via `agent-bridge/` (protocol in
  `agent-bridge/README.md`).
- Rollout-depth ablation is kept out of the report/deck.
- Goal: finished, credible, public work — clean reproducible repo, open
  preprint with honest results, at least one clear positive result (also
  serves the user's AI/ML job search).

- **Lab PC (2026-12-08):** experiments run on a lab PC shared with the
  supervisor, reached over AnyDesk. **No Claude Code, SSH tools or system-wide
  installs there**, and nothing may touch the supervisor's files. Agreed
  workflow ("git bridge"): the user keeps a personal `git clone` in their own
  folder on the lab PC; Claude writes one self-contained script per experiment
  (writes only inside the repo folder, no sudo / `rm -rf`, prints its plan
  first), the user runs `git pull` + that script (long jobs under `nohup` or
  `tmux`) and pushes results with `git add -f results/...`; all analysis,
  plots, report and deck work happens in the cloud session.
- CPU-only work (classical/SCIP runs, analysis, small dynamics checks,
  imagined-diving prototyping) runs in the cloud session (4 CPUs, 15 GB, no
  GPU) once the checkpoint is pushed; only GPU work (retraining, full neural
  benchmarks) goes to the lab PC.

## 6. Plan

**[Proposed test after 021](research/optimality-aware-diving.md#4-a-minimal-experiment-sequence) (2026-12-24).**
Compare one imagined update with copying the latest embeddings at identical
two-step refreshes. Verify the frozen encoder matches v3 and keep the LP
mask rule, completion-cost head and repair fixed. Include multiple LP dives
in a common time budget for any deployment comparison.

**Two fallback studies (2026-12-23).** Inspect job 016 JSON for all four
checkpoint paths. It measures static imitation against MF and SB. PC-0
depends on the LP history, so use the `branching` group on fresh instances
to compare the validated policy, hybrid depths, PC-0, genuine MF and SB-4.
For [imagined diving](research/imagined-diving-and-dynamics-objectives.md)
compare the new [within-parent ranking proposal](research/branching-diving-pilot-2026-12-23.md#next-decision)
against a direct scorer, keeping LP schedules, repair and time matched.
No changes to the lab queue.

**Proposed dynamics check after product-SB evaluation (2026-12-21).**
Compare a frozen policy on parent, imagined and real child embeddings with
the same inherited candidate list. Swap sibling directions as a control.
If the real child helps, isolate one [child policy loss](research/algorithmic-reasoning-child-decisions.md#one-proposed-change)
before changing architecture. This measures the next decision. Ranking
current branches by expected work remains a separate question.

**Proposed follow-up after product-SB evaluation (2026-12-14).** On held-out
instances, compare direct work prediction with one- and two-level tree backups
using real child LPs and a fixed continuation rule. Substitute imagined states
only after the real-state score helps. See [protocol](research/tree-value-backups.md#decision-protocol).

**Next-week target (2026-12-12): one clean positive result + an ablation per
component.** Main line: lookahead correction at scale (lab job 009). Backup
lines running in parallel:
- B1 full-solver result: joint-v2 policy vs old policy vs PC on easy (CPU,
  `results/v3/`), then medium on the lab GPU.
- B2 dynamics as representation learning: job 010 = joint settings without
  L_dyn; if joint (with L_dyn) beats it on policy quality, the dynamics loss
  is justified even without lookahead.
- B3 standard imitation ablation (Codex task 2026-12-12-ablation-suite):
  acc@1/acc@5/SB-rank on fresh SB-labelled nodes for every checkpoint.
- Cuts: zero-half root cuts (−31% nodes easy) as the cut component's result.

**Next (CPU, here):**
1. ~~Zero-half separator~~ done (§2): 13% of root gap on easy. Next: add it to
   the solver as a cut mode and measure end-to-end on easy (solvable: nodes
   and time to optimality) and medium (gap at time limit). Original spec:
   zero-half separator (original rows) + exact MIP reference; measure root
   gap closed over rounds on easy vs. SCIP zero-half (6.84%) and our Gomory
   pool (2.65%). Re-measure medium with explicit LP re-solves (the SCIP
   dual-bound harness gave impossible negative values).
2. ~~Real-child dynamics check~~ done (§2): score is the bottleneck → retrain
   the child-scoring heads on directional child outcomes (bound gain / work),
   and compare with a direct directional-score predictor.
3. Collect (state, separation round, next state, time) transitions with our
   solver for the cut-or-branch decision.

**Next research direction: imagined diving** (learned primal heuristic).
Fix variables one at a time; between real LP re-solves, advance the state with
`dynamics_step_full` instead of solving an LP; track Set Cover row coverage
exactly. Reject locks that leave an uncovered row with no free option.
Repair and verify the cover. Parameter `k` = fixings between LP solves (`k=1` ordinary learned
dive, `k=∞` fully imagined). Aim: good solutions fast (primal gap / primal
integral), not optimality proofs.

Before the retrain (CPU, this order):
a. ~~**Cut-opportunity check**~~ **done 2026-12-09 → no headroom; drop learned
   cut selection as a research claim (keep cuts as an optional solver
   feature).** User overruled dropping cuts (2026-12-09): cuts stay; next is
   the SCIP headroom check (done, see §2) and the Codex cut-design task.
   Original spec
   (no checkpoint needed): on held-out root LPs,
   per-cut reoptimised bound gain → pool opportunity (best cut vs. none),
   selection opportunity (best vs. random / raw violation / efficacy /
   attention), joint gain of several cuts and re-solve cost.
b. **Real-child dynamics check** (needs the checkpoint): same shortlist ranked
   by policy, imagined children, real LP-solved children with the same score,
   plus a direct directional-score predictor; judge by regret on downstream
   work for small solvable instances.
c. Decide the training objective separately for branching and diving
   (`docs/research/branching-and-diving-theory.md`); consider a constraint-
   propagation transition (PlanB&B-style) if (b) localises error to variables
   sharing rows with the fixed column.
d. Fix the data/benchmark issues in §4; drop the cut loss from Phase 4 unless
   (a) justifies cuts.

Steps:
1. Fix training flaws 1–2 and the crash bugs; retrain once (user's server),
   keeping Phase 2/3/4 checkpoints from the same run.
2. Offline go/no-go (primary endpoint: paired difference in next-variable
   agreement / regret at depth 3, predicted vs. frozen, real re-solve as
   reference; report depths 1/5/10 with instance-resampled intervals): on ~50 instances record real dive trajectories; at depths
   1/3/5/10 compare predicted vs. true `z` (latent error), decision agreement
   and value error against a frozen-state baseline. Go if predicted states beat
   frozen ones on decision agreement at depth ≥ 3.
3. If go: `bnb_wm/solver/imagined_dive.py`; compare against greedy (Chvátal),
   LP diving, policy-with-frozen-state, SCIP heuristics at equal time.
4. Add a second problem class with harder feasibility (combinatorial auctions
   or capacitated facility location).
5. If no-go: write up as a controlled negative study (workshop / arXiv).

Other open items: easy-tier and dynamics-check runs; equal-node analysis from
anytime traces; per-run figures (need raw JSONL); GCNN and PlanB&B baselines
(PlanB&B — Strang et al., AAAI 2026, arXiv 2511.09219 — released a Set Cover
checkpoint; check licence, generator and CPU feasibility); release checkpoint
+ raw results.

## 7. Session log

- 2026-12-23: report, deck and figures relabelled: solver-level "Most-fractional" → "Pseudocost (PC-0)" with a definition; MF-blend unchanged.

- 2026-09 → 11: rebuttal work — diagnosed and fixed the time-limit bug, built
  benchmark/analysis tooling, ran corrected benchmark on the server, wrote the
  MTech report, full code read-through, updated the presentation, created this
  file and `CLAUDE.md`.
- 2026-12-01 → 08: added `CLAUDE.md`, this file, project skills
  (`/run-benchmark`, `/update-figures`, `/lit-review`, `/wrap-up`) and a
  personal cloud environment **bnb-world-model** whose setup script installs
  all dependencies (pick it when starting a session). Decided the lab-PC git
  bridge (§5). Revised CV points saved in `docs/notes/cv_points.md`.
- 2026-12-09: traced the collector, training phases, corrected solver, benchmark
  and report on revision `03580e7`. The five test modules covering LP status,
  rollout, sequence targets, checkpoint compatibility and neural search passed
  all 453 cases on CPU. This was a code review with no new research results.
- 2026-12-09: added [completion review](COMPLETION_REVIEW.md) with CPU
  counterexamples for Ecole cut reconstruction, feature layout, optional
  encoder gradient checkpointing, benchmark resume and certification checks.
  The proposed experiment gates are recommendations pending a new run.
- 2026-12-09: added the [branching and diving theory review](research/branching-and-diving-theory.md), with a checked four-variable Set Cover example and a proposed real-child scoring comparison.
- 2026-12-09: compared five published approaches with the [current dynamics and cut-selection paths](research/dynamics-and-cut-selection.md), including real-child and single-cut reference comparisons for a future run.
- 2026-12-09: merged the agent-bridge protocol with the two research commits
  and added the completion review to version control. The bridge queue was idle.
- 2026-12-09 (Claude): reviewed the completion review and both research notes;
  spot-checked the resume key, policy-mode dynamics calls, `incumbent_check`
  and the collector matrix reconstruction (all confirmed). Recorded the issues
  in §4, narrowed the cut-ablation claim (§2), added the pre-retrain CPU checks
  to §6. Started the cut-opportunity check.
- 2026-12-09 (Claude): ran the cut-opportunity check (30 easy + 15 medium,
  seeds 0/2/3): whole root Gomory pool closes ~2.7% / ~0.2% of the gap; plain
  violation top-10 already matches greedy and the full pool. Results in §2,
  raw records in `results/cut_opportunity/`. Next: real-child dynamics check
  (needs the checkpoint).
- 2026-12-09 (Claude): user decided cutting planes stay central. Ran the SCIP
  per-separator headroom check (§2): zero-half best on easy (6.8% of gap vs.
  3.1% Gomory), nothing measurable on medium. Opened Codex task
  `2026-12-09-setcover-cuts` (strong Set Cover cuts, learned cut-loop decisions,
  benchmarks, design proposal).
- 2026-12-11 (Codex): completed the [Set Cover cut research handoff](../agent-bridge/archive/2026-12-09-setcover-cuts/report.md) and [decision-relevant dynamics review](research/decision-relevant-dynamics.md). These are theoretical design proposals based on published work and existing project records.
- 2026-12-11: lab-PC runner set up and job 001 passed (checkpoints published).
  Reviewed Codex's cut report and dynamics note, verified the maths, archived
  the task, recorded the cut design (§5) and next CPU steps (§6).
- 2026-12-11: real-child dynamics check (§2): policy beats MF; neither
  imagined nor real-child scoring beats the policy → fix the score/targets
  before the transition.
- 2026-12-11: zero-half separator closes 13.2% of the easy root gap (vs. 2.5%
  for our Gomory pool, 6.8% for SCIP's zero-half); medium still ~0.3%.
- 2026-12-11: trained child-outcome heads on real subtree work (frozen phase-3
  model): no significant gain over the policy yet; SB oracle shows headroom.
- 2026-12-11: zero-half end-to-end: −36% nodes on easy, but slower in time at
  both tiers with fixed policies; per-instance oracle choice saves ~8% time.
- 2026-12-11: vectorised zero-half separator (30–60× faster). Root zero-half
  −31% nodes on the 30-instance set (time 0.97, within noise); medium gap unchanged.
- 2026-12-11: learned per-instance cut mode (130 test inst.): no gain (1.03×);
  oracle 0.83× but unpredictable from root features; cuts pay off on hard
  instances (> 10 s: 0.94–0.96×). Retrain fixes in code. Pilots 003–005: heads-only
  ~19 min/epoch (all 3,251 HiGHS files); joint (+L_dyn) fits at batch 16 /
  path 8 with no OOM, ~70 min/epoch. Full retrain queued: 006 heads (≤15 ep),
  007 joint (≤8 ep) → `checkpoints/retrain_v2/{heads,joint}/` pushed back.
  Training data lives read-only in the old folder
  (`varun/bnb-world-model/bnb-world-model/data/highs_trajectories`).
- 2026-12-14 — [Six-paper review](research/tree-value-backups.md) and replay of
  99 easy parents. Imagined scoring vs joint-v2 policy reduced work on 18,
  increased it on 46 and tied on 35. No new training or solver runs.
- 2026-12-21 — [Algorithmic reasoning and state abstraction](research/algorithmic-reasoning-child-decisions.md).
  Reviewed 16 papers and 345 saved transitions. No training or solver runs.
- 2026-12-21 — [Graph dynamics and cuts](research/graph-locality-and-cut-generation.md).
  Matched 103 sibling pairs and checked five sources. No solver or training changes.
- 2026-12-23 — [Hybrid branching](research/hybrid-branching-and-selective-inference.md) and [imagined diving](research/imagined-diving-and-dynamics-objectives.md).
  Audited PC vs MF and [replayed 100 roots and 103 sibling pairs](research/fallback-evidence-2026-12-23.md). No new training or solver runs.
- 2026-12-23 — Verified shared branching changes, isolated PC timing and added
  [paired CPU dive controls](research/branching-diving-pilot-2026-12-23.md). 514 tests passed, two known dataset failures. No lab jobs.
- 2026-12-24 — [State transition graphs and diving](research/optimality-aware-diving.md).
  Reviewed 21 primary works, audited 100 small and 30 easy instances and reanalyzed saved dives. No lab changes.
- 2026-12-24 — Verified the matched copy controls and restored medium bounds at
  `452b135`. Added paired intervals in §2. No training or queue changes.
- 2026-12-24 — [Checked completion-cost diving](research/completion-cost-validation.md)
  against frozen membership and LP controls on 60 new instances. No lab changes.

- 2026-12-25 — Built and checked the 21-page report from a clean source
  directory. Restored the deck logo, fixed layout and PDF anchors, and
  corrected the MuZero BibTeX entry type. No experimental changes.

- 2026-12-29 — [Counterfactual branching review](research/counterfactual-branching.md) and offline audit of 19,850 corrected deep nodes. Three candidates retain 76% of the top-five reduction in SB regret on 990 exhaustive nodes. Paid split verification trails continued search on average in frozen-frontier replay. Proposed exact reranking against A-3 before training. No solver changes.

- 2026-12-30 — [Dynamics objectives and planning](research/dynamics-objectives-and-planning.md). On 985 fully probed A-3 children, perfect reranking of two inherited candidates gave 0.231 regret vs 0.114 for the real child’s pair and 0.360 for its sibling’s. Proposed pre-action supervision for directional gains, successor proposals and interaction residuals. Offline audit only.

- 2026-12-30 — [Solver objective and time-to-quality audit](research/solver-objective.md). A-3 + diving first matched the per-instance SCIP final gap in median 16 s on 10/10 medium runs, both bounds together on 6/10. Exploratory event replay, no optimality speedup claim. Mean peak process RSS higher than SCIP.

- 2026-12-30 — [CutWorld and action-conditioned JEPA](research/cutworld-vs-jepa.md). Compared variable updates and rollout supervision with V-JEPA 2-AC. Proposed a paired sibling-response diagnostic before training. Architecture review only.

- 2026-12-30 — [Branch-response theory](research/branch-response-theory.md). Derived a product ranking guarantee, an odd-cycle locality counterexample and a dual-weighted successor target. Theory only, no experiments or architecture changes.

- 2026-12-31 — [Comparative branch-response review](research/comparative-branch-response.md). Distinguished achievable override gain from the oracle, derived an A-3-relative loss and a directional dual-price query. Literature and theory only. Stage 3C remains on hold.

- 2026-12-31 — [Mechanics of LP reoptimisation](research/optimisation-mechanics.md). Reviewed five approaches after Stage 3E. Derived a dual-direction rejection rule, an active-column price query and a feasible Set Cover repair. Proposed a saved-data screen only. No runs or solver changes.

- 2027-01-01 — [Intervention research and designs](research/intervention-design.md). Exploratory HiGHS screens on five medium and five hard development roots. Four split-cut rounds lost to four best-bound expansions on 10/10. Restricted uniform q=3–5 subsets found no violations. An oracle 32-pivot basis saved time before acquisition cost, but reverting one balanced pair lost 3.64 ms on hard on average. No training or production changes. Next gates are nonuniform CG feasibility and realistic deep-node basis costs.

- 2027-01-01 — [Path E parity inference](research/path-e-inference.md). Keep E open. Correction to the interpretation of the CG screen: hard roots do have zero-half violations ≥0.498. The earlier ~0.004 was a mean over best found violations. On the same ten development roots, slack-ordered parity elimination met a violation upper bound on 9/10 within 1e−6. Five original-row rounds with heuristics closed 1.388% / 0.326% (medium / hard). First parity pool dual support preserved its full bound with 14.2 / 21.0 cuts on average. Hindsight only. Next check is whether compressed subsets pay in real search before training. No production changes.

### DP runtime follow-up — implementation ready, frozen replay pending

Added opt-in DPfast and DPcheck in the controlled harness. 200 paired
real child LP states with synthetic weights and scorer inputs gave
1.19 → 0.41 ms for features, head and choice, with all choices identical.
Nine kernel tests pass. Old logs still average −0.204 points even crediting
all reranking time in advance within recorded trajectories. Seed 750504
dominates the LP-time difference. See docs/research/dp-fast.md and
tools/check_dp_fast.sh. The four untracked DP/A-3 artifacts are absent in
this checkout. No trained-policy timing, change to A3dive or new evidence
of independent world-model benefit. Project remains open.

### DPfast LP-time audit

Saved logs give +1.155 s LP vs A3, of which +0.096 s is explained by
iteration volume at A3 rates. Mean absolute LP differences on identical
DP and DPfast logs are 2.691 s, close to 2.815 s between DPfast and A3.
Timing variation prevents attributing the excess to tree structure.
See docs/research/dp-fast.md and tools/dp_lp_audit.py. The interleaved
tools/dp_lp_pairs.py smoke passed both orders on identical LP streams.
Full diagnostic requires the original untracked checkpoints. No training.
