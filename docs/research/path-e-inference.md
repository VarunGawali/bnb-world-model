# Path E · Finding violated cuts and predicting which ones matter

2027-01-01. Exploratory follow-up to [the CG screen](cg-headroom.md). No model training or production changes. Questions: Did the separator miss strong violations? Does fixing separation improve the dual bound? Can we predict a useful subset before reoptimisation? What test would justify training?

## Findings

- The earlier statement that hard roots have essentially no violated CG cuts is false. All five admit zero-half cuts of violation ≥0.498. The earlier achieved bound and inconclusive verdict stand.
- On nine of ten development roots a parity computation brackets the best zero-half violation to 1e−6, subject to LP-point precision. This does not certify closure or maximum objective lift.
- Five rounds of parity plus heuristic cuts closed 1.388% medium and 0.326% hard, below four branching expansions. Repeated aggregation over prior cuts helped less here.
- In the first pure parity pool, about 4–5% of cuts sufficed to reproduce the full bound. This is a useful target for inference. Learning to choose from the pool alone cannot exceed its full LP bound at that state.
- Keep E open for inference over **sets of cuts**. First require a practically useful gain with oracle subsets in real search. No positive world-model attribution yet.

## Where the earlier inference broke

[Code](../../tools/cg_headroom.py) optimises violation in a difficult MIP. Even the root heuristic has a nine-row default in [zerohalf.py](../../bnb_wm/solver/zerohalf.py). Here the most violated witnesses used 79 / 120 original rows on average. The MIP allows that size, but its search missed them. Its stored dual limit of 0.5 was close to attainable. Also, 0.004 hard was the **mean of the per-instance maxima** for k=2, not the maximum. One saved root reached 0.01223. The earlier job function records a SCIP scalar reference and total cut count. It does not implement the documented check against an incumbent vector. Validity relies on the algebra and exact rebuild.

The continuous formulation floors multipliers to thousandths before rebuilding. Integer-boundary crossings can change both sides. Log model violation next to rebuilt violation before diagnosing future seed or rounding losses. Our successful test uses only halves, where that issue does not arise.

## Algebraic inference without a separation MIP

Use the integer system Hx ≥ b containing original covering rows, x ≥ 0 and −x ≥ −1. At the LP point let s=Hx−b. A subset u of rows with even column totals and odd RHS yields

    (uᵀH/2)x ≥ (uᵀb+1)/2,    violation = (1−uᵀs)/2.

The left side is integral for every binary x. Lower-bound rows encode rounding up odd coefficients. Upper-bound rows can instead round down while also changing the RHS. This covers root zero-half separation with bounds for positive violation. Even RHS with even coefficients cannot cut a feasible LP point.

[Algorithm](../../tools/parity_inference.py). Sort the rows by increasing slack. Reduce the coefficient bits modulo two against earlier independent rows while tracking source indices. When a dependency has odd RHS, recover its multiplier set and rebuild coefficients with integer sums. Distinct later dependencies yield alternative cuts. The number of candidates here is specific to this elimination order.

**Why an upper bound follows.** Until the first odd dependency, the RHS parity is a consistent linear function on the span of processed coefficient vectors. Thus no subset within that prefix works. Any successful subset must include a row costing at least the first inconsistent slack τ. For feasible x, violation is at most (1−τ)/2. The implementation conservatively includes the sum of negative numerical slacks in the cost lower bound. A witness reaching the bound maximises violation. This bottleneck argument does not generally minimise total slack. The remaining mismatch on medium seed 1604 is about 0.00143. No general optimality claim follows for other denominators.

## Measurements and limitations

Five roots per tier, seeds 1600–1604 as before, hashes checked against [frontier records](../../results/interventions/frontier.jsonl). Reused SCIP incumbents U. Shares are 100 times LP lift divided by U minus the original LP value. Unproven incumbents can understate shares by different factors across instances. All averages give each root equal weight.

| Measure | Medium | Hard |
|---|---:|---:|
| Earlier seeded k=2 best violation, first round | 0.12388 | 0.00396 |
| New best / upper | 0.49888 / 0.49917 | 0.49942 / 0.49942 |
| Nonzeros in most violated cut | 973 / 1000 | 1993 / 2000 |
| Gap closed by most violated cut | 0.258% | 0.075% |
| Ten most violated | 0.422% | 0.134% |
| Whole parity pool | 0.654% | 0.194% |
| Pool size / positive dual subset | 285 / 14 | 583 / 21 |
| Positive dual cuts among ten most violated | 1.8 | 2.2 |
| Five original-row rounds including heuristic | 1.388% | 0.326% |
| Five rounds allowing previous active cuts | 1.262% | 0.275% |
| Previous continuous CG, five rounds | 0.450% | ~0% |
| Four most-fractional best-bound expansions | 6.069% | 3.089% |

**Why compression works.** For each full-pool optimum, remove cuts with zero dual multiplier. Dropping them preserves the primal optimum as a feasible point and preserves an optimal dual certificate, so the bound stays equal. We used a 1e−9 threshold and re-solved the subset to check objective agreement within 1e−6 for every root and final batch. Alternate optimal duals can select different subsets. Individual positive multipliers do not prove necessity.

**Budget caveat.** The five-round runs reoptimise hundreds of cuts per round, retain positive-dual rows, regenerate at the resulting LP point and include up to 20 heuristic proposals. Both arms start each solve from the original padded root basis. The prior protocol committed up to ten per round. The improvement combines more candidates, removal, new inference and changed budgets. This follow-up is exploratory, with no wall-clock comparison. More rounds can change subsequent LP vertices. The rank comparison is between two procedures, not nested closures. The compact rows are few but still dense. Neither their tree benefit nor CPU profitability has been established.

## A second route tested · infer unavoidable cost on small row blocks

[Prototype](../../tools/cover_inference.py). Choose 14 priced rows S. Put nonnegative integer weights p on those rows and t on nonnegative reduced costs of incident columns, flooring at scale 10⁶. Set w=A_Sᵀp+t. Compute the **exact** minimum h of wᵀx over binary covers of S. Each feasible full cover must satisfy Σ min(w_j,h)x_j ≥ h. Solve by memoised subsets of uncovered rows. Pick a remaining row and minimise the cost of a covering column plus the cost for the remainder. Nonnegative costs and identical coverage permit keeping only the cheapest representative of a mask.

For the original objective, replacing p/10⁶ of parent dual prices and t/10⁶ of positive reduced costs by this inequality gives lift at least (h−Σp)/10⁶, up to parent LP tolerances. A cover hitting each selected positive-price row exactly once using zero-t columns makes that excess zero. Conversely zero excess requires such a cover. Hence small blocks can be defeated by cheap substitutes. We tried 24 random and 24 conflict-directed blocks per root. The latter try to eliminate private zero-cost substitutes by adding overlapping priced rows. **All 480 gave zero excess.** This rules out these small supports as a source of that guarantee. It does not rule out larger blocks, alternative weights or lift from zero-excess cuts.

## Primary literature and implementations

| Primary source | What it establishes | Implication for CutWorld |
|---|---|---|
| [Caprara & Fischetti, Mathematical Programming 1996](https://doi.org/10.1007/BF02592196), [Koster, Zymolka & Kutschka, Algorithmica](https://doi.org/10.1007/s00453-008-9218-7) | Zero-half family and separation algorithms. Bibliographic anchors, no experimental figures imported. | Treat parity as established optimisation machinery. |
| [SCIP zero-half source](https://github.com/scipopt/scip/blob/master/src/scip/sepa_zerohalf.c), [HiGHS Mod-k source](https://github.com/ERGO-Code/HiGHS/blob/master/highs/mip/HighsModkSeparator.cpp) | SCIP uses a mod-2 matrix with reductions. HiGHS uses finite-field systems for 2,3,5,7 and cut postprocessing. | Direct implementation prior art. The standalone LP wrapper does not invoke those MIP routines. No claim that our separator beats them. |
| [Deza et al., Learn2Aggregate 2024](https://arxiv.org/pdf/2409.06559) | Learned row filtering vs full CG-MIP on five families including Ecole Set Cover. Large SC gap-closure ratio 2.59. | Keep proof support distinct from cut-pool support. A tiny source whitelist can exclude the witnesses found here. |
| [Cheng & Basu 2024](https://arxiv.org/pdf/2405.13992) | Learn a parameterised generating function with tree size as downstream metric, compared with GMI on selected distributions. | Select generation parameters by search benefit. |
| [Becu et al. 2024](https://arxiv.org/pdf/2411.15090) | Reuse GMI aggregation weights on related MIPLIB perturbations vs Gurobi defaults. | Repeated matrices allow reuse. Our independent matrices require transferable row features. |
| [Chen, Günlük & Lodi 2023](https://arxiv.org/pdf/2301.13149) | Recover Dantzig–Wolfe bounds with block cuts on multiple and temporal knapsack. | Motivation for local objective proofs. Our small-block recursion does not compute a full DW bound. |
| [Eifler & Gleixner 2023](https://arxiv.org/pdf/2303.12365) | Safe rounding and verification of GMI generation in rational MIP. | Verify discrete witnesses, independently of neural confidence. |

## Recommended path to learned inference

1. **First test whether compressed cuts are worth carrying.** Replay the first pure parity pool on development instances. Compute its positive-dual support offline. Inject only those original-row cuts at the root. Compare A-3 + diving without cuts, same-count top violation, same-count efficacy, random, and the hindsight subset. Include an equal-time run even for the free oracle, charging insertion, re-encoding and all subsequent LP costs. Keep an additional matched-node measure. Verify compatibility with augmented rows in the A-3 scorer, basis padding and dive feasibility. Recomputing features on a changed graph is mandatory. Free oracle acquisition is an optimistic diagnostic, not a deployable timing. Failure weakens this pool-selection strategy, not all cut generation.
2. **If useful, train a transition model to choose batches.** Input the current LP and a proposed valid cut subset. Encode the *source row masks, bound bits, slack costs and overlaps* instead of materialising a graph for every dense cut. Predict the post-batch changes in original-row prices, fractional set, pending candidate slacks, bound and iteration cost. Start with certified algebraic proposals and rank small batches by predicted marginal bound progress per total time, including skip. Update the imagined state between batches. No oracle prices in inference inputs. Exact HiGHS subsequently solves the chosen batch. Full-pool dual support supplies cheap weak labels. For identifying marginal value, collect subset outcomes and removal tests, since dual support is nonunique.
3. **If the pool itself limits scope, expand the generator first.** For a prime q, target Σ u_i H_i = 0 mod q and Σ u_i b_i = 1 mod q, u_i in 0…q−1. The valid inequality divides the coefficient sum by q and rounds the RHS up. Violation equals (q−1−uᵀs)/q. Try slack-ordered elimination over 3,5,7, varying tie order and pricing dual scarcity. Optimise joint lift. This is a principled alternative to a time-limited general MIP. Higher violation alone has already failed as a target. Rebuild in checked integer arithmetic and track proof scope.
4. **Protect attribution.** Compare against a direct set scorer with identical proposals, input features, labels and capacity, plus nonlearned violation, efficacy, source overlap, and an ablation without the state update. On fresh instances require better held-out successor prediction and paired equal-time gains over both A-3 + diving and the direct control. Use 300/600 s medium/hard budgets and charge all inference. The existing Stage 5 result makes this control essential. No production changes or training justified by the present screen alone.

## Reproduce

Use the project generator, highspy 1.16.1 and NumPy 2.6.0. Raw [parity](../../results/interventions/parity_inference.jsonl), [block](../../results/interventions/cover_inference.jsonl) and [summary](../../results/interventions/parity_summary.txt) are committed. For the numerical checks, instances were partitioned across workers without timing claims. Original records are unchanged.

```sh
export PYTHONPATH=. BNB_THREADS=1
python tools/parity_summary.py
python tools/parity_inference.py > /tmp/parity.jsonl
python tools/cover_inference.py > /tmp/blocks.jsonl
python -m pytest -q tests/test_parity_inference.py tests/test_intervention_certificate.py
```
