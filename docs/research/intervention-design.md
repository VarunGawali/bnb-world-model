# Cut generation and LP warm starts for CutWorld

2027-01-01 · Exploratory design and CPU measurements, before training

Which interventions can be certified? What does the same work buy in the tree? Can a predicted basis beat the actual parent start? How would we isolate transition learning from a direct score? Which work merits the next CPU budget?

## Summary

- A two-child certificate gives a strong single root cut. Four rounds lost to ordinary branching on all ten roots and cost more iterations. Keep paid split cuts as a control.
- Small uniform aggregates failed. Prioritise a bounded feasibility check of nonuniform restricted Chvátal–Gomory (CG) aggregates on priced rows. This family can go beyond single-variable splits and the existing half-integral separator. Its incremental value here remains unknown.
- An exact intermediate basis saves time if supplied free. With one wrong exchange, mean hard-tier time got worse on all five roots even though mean iterations fell. No evidence yet for learning complete bases.
- The common opportunity is to predict effects of **cheaply generated, verified** actions before paying for reoptimisation. Keep A-3 with periodic LP diving frozen. Neither prototype enters search or pruning.

## Primary sources and closest controls

Links lead to papers. Code marked unknown means availability was not checked. Cross-paper numbers use their own baselines.

| Source | Method, data and comparator | Finding relevant here | Code |
|---|---|---|---|
| [Tang, Agrawal & Faenza, ICML 2020](https://arxiv.org/pdf/1906.04859) | Sequential reinforcement learning over Gomory candidates on synthetic IPs including packing, compared with hand rules | Improved gap closure on several families. Candidate availability constrains selection. | [Implementation](https://github.com/avrech/learning2cut) |
| [Paulus et al., ICML 2022](https://proceedings.mlr.press/v162/paulus22a/paulus22a.pdf) | Imitate single-cut re-solve oracle on multiple MILP families vs hand rules | Table 1 compares bound fulfilment and gap closure over 30 rounds. Include a direct gain scorer. | Unknown |
| [Deza et al., Learn2Aggregate, 2024 preprint](https://arxiv.org/pdf/2409.06559) | GNN restricts rows of a CG separation MILP vs full separation, five families including Ecole Set Cover | Table 2 reports large Set Cover gap-closure ratio 2.59 against its full separator. This is a relative result under a separation budget, not 2.59 points or a solve-time guarantee. | Unknown |
| [Balas & Kazachkov, 2024 revision](https://arxiv.org/pdf/2207.13619) | Points and rays from partial trees generate multi-term disjunctive cuts vs solver cuts | Stronger disjunctions can improve gap closure, with mixed solve-time returns. Charge tree construction. | COIN-OR implementation |
| [Kelley, Kazachkov & Ralphs, 2025 preprint](https://arxiv.org/pdf/2511.15873) | Reuse disjunctive proofs across perturbed MIPLIB problems vs fresh branch-and-cut | Useful on many challenging cases. Proof reuse is prior art. | [VPC](https://github.com/spkelle2/vpc) |
| [Turner et al., 2023 preprint](https://arxiv.org/pdf/2306.06050) | Use GMI cut information to guide hybrid SCIP branching | Reported 4% time reduction on affected MIPLIB cases. Reuse computed artefacts first. | Unknown |
| [Huangfu & Hall, 2018](https://arxiv.org/pdf/1503.01889) | Parallel revised dual simplex vs sequential implementation on LP benchmarks | Transpose solve, pricing, ratio test and sparse updates are coupled. Changing a basis also changes factorisation cost. | [HiGHS](https://github.com/ERGO-Code/HiGHS) |
| [Fan et al., ICML 2023](https://proceedings.mlr.press/v202/fan23d/fan23d.pdf) | GNN predicts basis statuses plus adjustment, real and synthetic LPs vs initialisation rules | HiGHS Table 2 shows varying dual simplex results. Their SC-1/2 are supply chains. Our comparator already has an optimal parent basis. | Unknown |
| [Liu, Pu & Ge, 2023 preprint](https://arxiv.org/pdf/2308.08171) | Imitate primal simplex pivot experts on LP families, including Klee–Minty analysis | Shorter pivot paths can incur extra tie-breaking time. Primal pivot results do not establish gains in dual repair. | Unknown |
| [Parker et al., CostStart, 2026 preprint](https://arxiv.org/pdf/2610.20892) | Learn basis, pivot policy and abstention from solver cost vs default and two learned initialisers | Across starts, 71% of log-time variance explained by pivot count vs 98.5% by instructions. Transfer to unseen classes can hurt. | [Release](https://github.com/flixpar/learned-simplex-warm-start) |

## E. Valid cut families and limits

For the original binary covering model minimise cᵀx subject to Ax ≥ 1. No universal ordering between families is assumed.

**Restricted CG.** Choose nonnegative integer row weights p and denominator q ≥ 2. Set a = ceil(Aᵀp/q), h = ceil(1ᵀp/q). Then aᵀx ≥ h by nonnegativity and integrality. Cap positive coefficients at h for binaries, since a selected capped item already satisfies the inequality. For integer data eliminate any whole multiples of q in p by subtracting original rows from the aggregation before rounding. Recompute everything in checked integer arithmetic. The residual inequality together with original rows implies the original untruncated CG inequality.

For a fixed support S and q, an exact separator for the **untruncated grid family** maximises h − x*ᵀa with integer 0 ≤ p_i < q on S, zero elsewhere, and 0 ≤ qa − Aᵀp ≤ q−1, 0 ≤ qh − Σp ≤ q−1. Bound support size and reject zero or duplicate rows. A time-limited incumbent is a proposal to recheck. Only a proven optimum rules out violations on that grid. q=2 recovers the half-integral case. At q=3,4,5 one obtains new residue patterns. Score actual LP lift after truncation. Violation alone is insufficient.

**Why prefer tight rows?** Write qa=Aᵀp+δ, qh=Σp+ρ. Then q times violation is ρ−pᵀ(Ax*−1)−δᵀx*. Thus ρ=0 or slack charge ≥ρ eliminates an untruncated proposal. Charge depends on slack, not dual price. Retain tight zero-price rows as well as priced rows. For a fast seed, take q+1 rows each with multiplier 1/q. The inequality demands two covers, giving coefficient two only to columns hitting every selected row. It is violated iff total fractional mass hitting the union plus mass hitting the intersection is below two. Use overlap to propose subsets, then exact arithmetic to check. Include random tight supports and full CG separation under the same time limit. Earlier [separator results](../PROJECT_STATE.md) make a repeat of plain q=2 low priority.

**Objective-directed disjunctive cut.** Write current rows Hx ≥ b, including only certified prior rows. Split on j. For each d=0,1 choose ANY nonnegative multiplier y_d, with v_d=Hᵀy_d. Choose common coefficients w_i for i≠j. Since x_i∈[0,1], each side implies

    w_{−j}ᵀx_{−j} ≥ β_d = bᵀy_d − d v_{dj} − Σ_{i≠j} max(v_{di}−w_i,0).
    w_{−j}ᵀx_{−j} + (β_0−β_1)x_j ≥ β_0.

This proves validity for every binary point, including when y is inaccurate. With optimal child prices and w_i=c_i, β_d equals the child optimum minus d c_j by bounded LP duality. Lower w_i to min(c_i,max(v_0i,v_1i)) without changing β. The implied objective is at least the interpolation of the two child optima. The weaker child's optimum is attained in the strengthened relaxation, giving exactly the best possible objective over the convex hull of this split. Thus no collection of valid inequalities for that same continuous disjunction can improve its LP bound further. This statement assumes both LP children feasible and finite. It does not cover multi-term disjunctions or extra integrality cuts.

[Prototype](../../tools/intervention_screen.py) uses micro-unit integer certificates, rounding prior-row LHS contributions upward and RHS downward. The floating solver receives scaled copies. Scope is the root. At depth, any proof using local bounds or rows must stay below that node. Production needs overflow guards, numerical scaling, violation and dominance filters, and scope tracking. The current global pool in [neural_bnb.py](../../bnb_wm/solver/neural_bnb.py) rules out silently inserting local cuts. Both branches already imply the split cut after branching on j.

## B. Safe intervention-specific starts

[LPBackend](../../bnb_wm/solver/lp_backend.py) installs a parent HighsBasis and appends committed rows as basic. This is the reference. With equality columns M=[A,−I] for covering slacks and basis B, a bound fixing leaves costs and matrix unchanged. Keeping a fractional basic variable basic after fixing preserves dual feasibility while generally violating primal feasibility. For a new cut aᵀx−s=h, append its slack basic. The enlarged basis has blocks [B,0; a_Bᵀ,−1], nonsingular, with zero new dual and basic slack aᵀx*−h. A violated cut supplies the infeasible leaving row. In both cases dual simplex has a natural start.

**Safe exchange.** For one unrestricted dual step select infeasible basic position i and p=B⁻ᵀe_i. Set y'=y+tp, so the leaving reduced cost is −t. Use t≥0 for an upper-bound exit and t≤0 for a lower-bound exit. A fixed variable allows either sign, choose the direction consistent with the violation. For each nonbasic k with reduced cost r_k, require r_k−t M_kᵀp ≥0 at lower and ≤0 at upper, ignoring fixed columns. Free nonbasics require equality. Starting from a dual feasible basis, the first finite blocking ratio in that direction supplies a tight entering column. A nonzero pivot makes the new basis nonsingular by the determinant ratio M_kᵀp. Enforce pivot tolerances, tie rules, updated statuses and explicit numerical checks. This describes the simple ratio test without bound flips. Let native simplex handle degeneracy, unstable pivots and bound flips. One violation and a unique blocker leave **no useful learned first-pivot choice** under this rule.

**Larger jumps.** Replacing positions I by columns J is nonsingular iff (B⁻¹M_J)[I,:] is nonsingular, by determinant expansion. Equal counts alone do not suffice. Require valid nonbasic statuses, check factorisation and dual feasibility before calling a jump dual-feasible. Even a nonsingular proposal can be slow. Use the public basis API only as a start hint, log rejection and repairs, restore parent on failure. No model estimate or partial solution can close a node. Respect the remaining cumulative time limit. The public Python backend currently sets statuses, not a custom in-loop pivot rule. Any native implementation must charge factor updates and API overhead. The screen below deliberately tests corrupted hints with HiGHS allowed to repair them.

## Measured headroom

[Summary](../../results/interventions/summary.txt) · [root records](../../results/interventions/roots.jsonl) · [frontier](../../results/interventions/frontier.jsonl) · [damage](../../results/interventions/damage.jsonl).

Five development seeds 1600–1604 per tier, six most fractional root variables, both sides. Medium hashes match Stage 3 training data. These ten roots, not 120 independent instances, are the sampling units. No checkpoint, pruning, diving, SCIP comparison or full tree claim. Same generator as production. Single-thread HiGHS 1.16.1, presolve off, cleared solver with explicit basis, shuffled timed alternatives, one sample per method per child. Timing includes setBasis and run, excludes model construction, status generation, prefix computation and clearSolver. Production uses a persistent solver. All tested starts returned optimal objectives within 1e−6 of parent-start solves.

**Additional restricted CG screen.** [Records](../../results/interventions/aggregate.jsonl). Per root, six overlap pools of 16 tight rows (up to ten incident on the split column, then high LP-weighted overlap) and six random tight pools. Enumerated every q+1 subset within each pool with unit weights for q=2…5. The 1,770,720 subset checks include repeats. Violation threshold 1e−6 on positive LP support, full-row recheck for accepted cuts. Applied up to eight most violated per pool and denominator. For q=2, overlap found 18 violations on medium and 2 on hard, including repeats. Mean best pool lift was 0.01977 / 0.000083. Random found none. No q≥3 subset violated in either pool. Do not train on these proposals. Larger supports, nonuniform multipliers and stronger disjunctions are still open.

| Mean increase in raw LP objective | Medium | Hard |
|---|---:|---:|
| First split cut | 0.45336 | 0.34771 |
| Hindsight best of six | 0.52082 | 0.41868 |
| All six together | 0.52969 | 0.43554 |
| Four successive split-cut rounds | 0.55845 | 0.49963 |
| Four best-bound expansions | **0.88684** | **0.86419** |
| Mean iterations for cuts / search | 1959 / 838 | 3587 / 1841 |

Almost every coefficient was nonzero. Worst shortfall from the weaker child was 0.000121. The first split gains almost exactly what branching would. The six-way choice offers only 0.067 / 0.071 over taking the first. In the sequential comparison both use eight child solves and most-fractional branching, with four extra re-solves for cuts. Search keeps the frontier. Cuts restart from the strengthened root and can revisit a variable. Cuts lost on 10/10 despite more work. These are different policies with equal numbers of child probes, not equal time. No conclusion about cheap CG generation, downstream cut reuse or A-3 follows.

| Mean LP iterations / mean ms including basis installation | Medium | Hard |
|---|---:|---:|
| Parent default | 99.25 / 13.52 | 223.97 / 91.18 |
| Parent Dantzig | 316.75 / 26.16 | 1030.97 / 256.06 |
| Parent Devex | 183.48 / 16.23 | 482.38 / 123.53 |
| Free basis after 8 real pivots | 91.25 / 12.31 | 215.97 / 89.24 |
| Free basis after 32 | 67.25 / 10.22 | 191.97 / 81.88 |
| Free final basis | 0 / 1.73 | 0 / 10.88 |

Even perfect choice among the three tested edge strategies saves zero iterations. The recorded prefix basis is privileged information. Computing those pivots first spends the very work credited as saved. Free final status installation gives a reference for possible savings, not a deployable predictor or a universal bound.

**Follow-up sensitivity, exploratory.** Repeated the 32-step screen, reverting k random entering and k leaving statuses to parent values, protecting the fixed column from reversion. These are balanced errors, not necessarily actual exchange pairs. HiGHS could repair them. Mean ms saved per child in this separate run:

| Reverted pairs | Medium | Hard |
|---|---:|---:|
| 0 | +2.964 | +7.621 |
| 1 | +0.769 | −3.644 |
| 2 | −0.078 | −4.410 |
| 5 | −1.264 | −10.252 |

One error reduced average hard iterations from 224 to 206 but cost time on all five roots on average. For an illustrative mixture of perfect and one-error predictions, expected net hard savings at cost c ms is 11.265p−3.644−c. At 0.5 ms, p must exceed 36.8%. Medium one-error savings leave just 0.269 ms at that cost. This is scenario arithmetic. Actual errors could be worse, correlated, or repairable. None of these results justify paid exact prefixes or direct hard-status training.

## Two model designs and decisions before training

**E first.** Generate valid restricted CG actions (support, denominator, multipliers) and always include skip. Cache row slack, dual, fractional support and reduced-cost summaries once. For each proposed row, encode its coefficients, violation, residue charges, overlap with the basis and existing cuts. Use a shared bipartite encoder plus action-conditioned residual updates of affected row and variable states. Predict successor fractionality, slack changes on existing rows, reduced-cost movements, bound lift and additional LP time. For a batch update the state after each proposed cut and condition on earlier selections. Evaluate observed LP changes on isolated copies. Relative gain and runtime losses compare proposals at the same parent, with auxiliary successor targets; exclude unresolved probes, charge their time. No ground-truth child inputs at inference.

First compare q=2, q=3/4/5, full vs restricted separation, greedy overlap, random tight support, no cuts and paid continued A-3 search. Use the same wall budget including separation, installation, larger later LPs and extra encodes. Start root only. Stop if even best measured batches cannot beat continued search at equal time. If only expensive separation finds useful cuts, learn support selection first. A direct separator policy is the relevant baseline.

**B second, independent of E.** Predict the effect of a proposed partial basis change for a branch or inserted cut. Encode fixed side or new row, violated basic position, parent statuses, sparse tableau projections and pivot margins. Predict distributions of entering and leaving statuses at 8 and 32 pivots and a residual state for remaining primal infeasibility, repair risk and remaining solve time. Use a small matched assignment over proposed exchanges and the block check above. Score parent, 8 and 32 alternatives with a cost head. Abstain when predicted time saved does not exceed full measured overhead plus uncertainty. Train with intermediate status supervision and paired time differences, never optimal overlap alone. No need for repeated Python inference per pivot. A realistic next screen must use actual deep parent bases, repeated time measurements and realistic structured errors. Stop before training if generating and checking proposals already consumes measured savings. Root timing is insufficient to green-light this path.

**Attribution and joint use.** The direct comparator gets the same action pool, features, data, capacity, compute and auxiliary labels, with a direct utility head. Also test without successor supervision, shuffled action conditioning and the unchanged production baseline. Evaluate held-out transition accuracy, then incremental policy benefit over the direct comparator on fresh instances, then end-to-end equal time. Treat DP's Stage 5 win as a warning. Only integrate individually successful paths in a 2×2 factorial with identical A-3 and diving. Report paired time to common bound and incumbent targets, unresolved counts, primal integral, final proven gap, memory and actual overhead. Secondary targets cannot substitute for an absent equal-time gain.

## Reproduction

From the repository root, use separate output paths to preserve the original timings. CPU only, one process at a time. The summary reads committed files.

```sh
export PYTHONPATH=. BNB_THREADS=1
python tools/intervention_screen.py > /tmp/roots.jsonl
python tools/intervention_frontier.py > /tmp/frontier.jsonl
python tools/intervention_damage.py > /tmp/damage.jsonl
python tools/intervention_aggregate.py > /tmp/aggregate.jsonl
python tools/intervention_summary.py
python -m pytest -q tests/test_intervention_certificate.py
```
