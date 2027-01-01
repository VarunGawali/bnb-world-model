# Stage 6 — world-model-assisted training of DP: feasibility assessment (no training; design for review)

1 January 2027. The DP solver confirmation is on hold (user). The question:
does the frozen Stage 5 EW carry transferable information that could
improve DP **through training alone**, with DP's inference architecture and
cost unchanged?

## 1. What is available

| Source | Representation / output | Coverage |
|---|---|---|
| EW (3 frozen seeds) | s_j (88, pre-transition); s′_{j,up}, s′_{j,down} (88 each, action-conditioned); up components (3); down entity outputs ŝ′_i (priced rows), m̂_k (48 columns), ĝ_rem; ĝ per side | any parent: forward pass only |
| DP (3 frozen seeds) | hidden h (108); pooled entity features; (m, a); auxiliary components (6) | any parent |
| Ground truth | gains and 3 aggregate components for **all six children** of every parent | 99,250 parents |
| Ground truth | entity labels (row slack, column movement, residual) | 49,226 matched, chosen, processed down children (biased; Stage 5 §2) |

**Consequences:**
- DP **already receives ground-truth aggregate-component supervision** for
  every child (auxiliary heads, β = 0.3).
- So the only label-type information EW could add beyond existing ground
  truth is:
  - (i) **entity-level predictions** for the about 83% of down children
    without entity labels, i.e. EW as a pseudo-label generator for
    counterfactual children;
  - (ii) EW's **inductive bias** (the action-conditioned state) as a
    representation target.

## 2. What EW knows beyond DP (saved-data test, done)

Script `tools/stage6_probe.py` → `results/stage6/feasibility_probe.txt` /
`.json`. Forward passes of the frozen checkpoints plus linear probes; no
network training. Selection instances for T1–T2; report set (exploratory)
for T3. Full parents only.

**T1 — can EW explain DP's errors?**
- Leave-one-instance-out ridge (α = 10) on DP's within-node centred
  log-product residual. Features are centred per node. Mean LOIO R² over
  instances, then over the 3 seeds:

| Features | R² |
|---|---|
| DP hidden h | −0.026 |
| h + EW predictions (log gains, 6 components) | −0.025 |
| h + EW action-conditioned states s′ | −0.047 |
| h + EW states + predictions | −0.046 |
| h + random projection of inputs (same width as s′) | −0.050 |

- **No candidate-relative information in EW predicts DP's residual.** EW
  states do no better than random features of the same width.

**T2 — are their errors correlated?**
- DP's and EW's centred errors correlate at **0.878**. They make the same
  mistakes.

**T3 — does the best combination of EW and DP predictions help?**
- The best weight on EW, chosen on selection, is 0.00 / 0.05 / 0.00 for the
  three seeds.
- Report recovery: DP 44.3 / 44.7 / 44.2% → ensemble 44.3 / 45.0 / 44.2%.
  EW alone 20–22%.
- Even optimal mixing of EW's outputs adds ≤ 0.3 points.

**Theory:**
- Distillation from a teacher that is (a) weaker on the target (21% vs 44%),
  (b) error-correlated 0.88 with the student, and (c) trained on the same
  labels the student already receives can only help through regularisation
  or dense pseudo-labels.
- T1 and T3 bound the first: no linearly accessible complementary signal.
- The second supplies EW-quality entity targets, and EW's down-child errors
  are 10–12% *worse* than DP's (Stage 5 claim 1). Those targets are
  unlikely to improve DP.
- A nonlinear transfer not visible to linear probes remains possible but
  unsupported.

## 3. Matched design, if the user still wants the test (not run)

All arms have DP's exact inference network (61,750 parameters, about
1 ms). Auxiliary heads are training-only and dropped at inference. Same
data, split, seeds (3), epochs, λ_aux = 0.3 and early stopping as Stage 5.

| Arm | Training-only auxiliary target | Controls for |
|---|---|---|
| DP0 | none beyond Stage 5 (existing checkpoints reusable) | baseline |
| DP-GT | entity-level ground truth (row slack, column movement, residual) on matched children only | direct supervision from real labels |
| DP-EW | frozen EW targets on **all** down children: entity outputs (ŝ′, m̂, ĝ_rem) + projection of h → EW s′_down (cosine loss) | world-model-assisted training |
| DP-EWshuf | the same EW targets, permuted across candidates within each node | candidate-specificity of the teacher |
| DP-EWrand | the same targets from a randomly initialised, untrained EW | "any extra target" regularisation |

- Teacher targets are precomputed once by forward passes (about 2 min).
- Cost: 5 arms × 3 seeds, about 3–4 min each with one worker (memory
  limit) — **about 1 h**.
- **Pre-registered attribution** (instance = unit; report set labelled
  exploratory; thresholded net as in Stage 5 §6E). All of:
  - DP-EW − DP0 ≥ 0.10 × max(DP0, 0), on ≥ 4/5 instances;
  - DP-EW > DP-EWshuf and DP-EW > DP-EWrand on ≥ 4/5;
  - reported beside DP-GT. If DP-GT ≥ DP-EW, any gain is credited to
    labels, not to the world model.
- Only if that passes: a fresh-seed solver test of DP-EW vs DP0, with the
  unchanged gates.

## 4. Assessment

- The saved-data evidence gives this route a **low prior**:
  - EW's states carry no linearly detectable information about DP's
    errors (no better than random features);
  - their errors are 0.88 correlated;
  - an optimal ensemble adds ≤ 0.3 points.
- **Recommendation:** record Stage 6 as a negative feasibility result and
  do not spend the roughly 1 h training. If the user prefers to close the
  question empirically, the §3 design is ready: it is matched,
  inference-identical and has sham-teacher controls.
