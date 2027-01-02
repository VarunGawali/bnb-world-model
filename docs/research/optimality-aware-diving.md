# What the state transition graph can teach CutWorld

24 December 2026 · [Primary literature](optimality-literature.md) · [Audit, data and reproduction](optimality-audit.md) · Code snapshot `7af3894`

## Questions

1. When does a shortest-path recurrence represent the Set Cover dive? Does it also model time to proof?
2. Which supervision follows for free from a single optimal cover? What survives a deviation or a time limit?
3. Can the present labels teach a bad choice, even with an optimal reference?
4. What should the dynamics model preserve, and does the current evidence isolate its contribution?
5. Which single comparison would change the decision to use dynamics?

## Findings

- **Use the graph offline.** A certified optimal cover yields exact remaining costs for *every subset* of that cover in a permanent, select-only formulation. One optimal path gives many positive examples and almost no evidence about how bad alternatives are.
- **The current target can reverse preferences.** The collector continues to reward membership of the root cover after taking other actions. We reproduced strict reversals on small problems and standard easy instances. These are counterexamples to interpreting membership as conditional optimality.
- **Choose the target that matches deployment.** The current repair can remove selected columns. For this pipeline, rank actions by the final cost after a matched continuation and repair. Keep exact permanent-fixing regret as a separate diagnostic.
- **Test whether the transition contributes.** Refresh every two steps and compare one imagined update with simply retaining the last embeddings on the same schedule. Both see today's LP mask. Existing periodic results cannot separate these effects.
- **Keep hybrid branching as the proof-time experiment.** An inexpensive cover can improve an incumbent. It cannot certify that no better cover exists.

## 1. The exact graph and the limits of the analogy

Take a fixed instance of binary, positive-cost Set Cover with unit row requirements, no side constraints and no exclusions. Column $j$ covers rows $C_j$ and costs $c_j$. Select columns permanently. Let $P$ be selected columns, $g(P)=\sum_{j\in P} c_j$ paid cost, and $U$ the rows still uncovered. The instance itself is implicit in the state.

| Lecture object | Exact residual problem | Present dive |
|---|---|---|
| State | $U$ suffices for remaining optimum | Fixed columns, LP solution and available candidates also affect decisions. Repair sees the selected set. |
| Actions | Any column covering a row in $U$ | Free fractional columns of the current LP |
| Transition | $T(U,j)=U\setminus C_j$ | Tighten a bound, re-solve the LP, possibly update embeddings |
| Edge cost | $c_j$, or reward $-c_j$ | Final cost can fall when repair deletes a column |
| Terminal | Empty residual, value zero | Coverage, integral LP, solver stop or step limit, followed by repair |

Every useful edge strictly decreases $|U|$. A topological order exists, and reverse induction gives

$$V^*(\emptyset)=0,\qquad V^*(U)=\min_{j:C_j\cap U\ne\emptyset} [c_j+V^*(U\setminus C_j)].$$

For an impossible residual set the minimum is $+\infty$. Each completion covers any chosen uncovered row, so an exact recursion may pivot on one row and consider just its incident columns. To score an arbitrary first action, force it before pivoting. A selected column has no uncovered row left, which is why the recursion needs no visited-column history. The worst case still has $2^m$ states for $m$ rows. Even acyclic shortest paths are expensive when the graph itself is exponential. Building the entire graph or adding Dijkstra online is unnecessary.

The **fractional mask can exclude every optimal action**. Give each of the three pairs of three rows a unit-cost column, plus a column covering all rows for 1.8. The LP buys half of each pair for 1.5 (dual row prices 0.5 certify this). The unique integer optimum uses only the all-row column. Each eligible fractional action costs at least 2 after permanent completion. For the current mask, measure regret against the best *available* first action and record the separate gap to unrestricted optimality.

Branching to prove optimality has a different structure. Choosing a variable creates two children. Both require resolution or valid pruning. Even in an idealized additive model the work term is local work **plus both** remaining workloads, minimized over variables. Incumbent updates, shared cuts, child order and pseudocost history couple those workloads in practice. The shortest-path recurrence applies to one construction path. Keep the solver's certificate checks untouched. See [tree backups](tree-value-backups.md).

## 2. What can be learned by working backwards?

Define the cost of forcing an unselected column and the excess over the optimum,

$$Q^*(U,j)=c_j+V^*(T(U,j)),\qquad r(U,j)=Q^*(U,j)-V^*(U).$$

**Interpretation.** $0\le r\le c_j$ because forcing a column restricts the feasible set, and adding it to an optimum always works. Zero means that *some* optimum contains it. For a completed permanent path, summing the regrets cancels intermediate values and yields final cost minus the root optimum. If a repair respects all locks, add its excess completion cost over the optimum at the last residual. If it deletes locks, this nonnegative decomposition no longer applies. For this additive cost problem use discount one.

**A free teacher on optimal prefixes.** Suppose $X^*$ is a certified optimal cover of cost $z^*$. For **any** $P\subseteq X^*$,

$$V^*(U(P))=z^*-g(P).$$

The rest of the cover attains that cost. Any cheaper completion joined to $P$ would improve the original optimum. Thus every remaining member of $X^*$ has zero conditional regret. This is the transferable idea behind [BQ-NCO](https://arxiv.org/pdf/2301.03313). Sample subsets and valid orders within an instance, split instances **before** augmentation and weight by instance. A cover of size $k$ has $2^k$ subsets, not $2^k$ independent samples. Different subsets may share a residual. Reconstruct the LP if learning from LP features. Arbitrary subsets need not be reachable under the fractional mask.

**Three traps.** An unmarked column may occur in another optimum. Once $P$ leaves $X^*$, even marked positives lose the guarantee. Finally a model can match every positive edge by predicting parent value minus the chosen cost for *every* action. Then every implied regret is zero. Absolute value fit or consistency alone cannot identify a ranking. Use conditional action comparisons.

**Time-limited references.** Let $L\le z^*\le B$ be a valid global lower bound and cost of a verified incumbent $X_B$. For $P\subseteq X_B$,

$$\max(0,L-g(P),L_{\rm residual})\le V^*(U(P))\le B-g(P).$$

Each remaining incumbent member has regret at most $B-L$, potentially too loose to rank. Off that path, use a feasible completion under the actual locks, e.g. add $X_B\setminus P$, and recompute the lower bound if practical. For child residual bounds $[L_j,B_j]$ **excluding** already paid costs, action intervals are $[c_j+L_j,c_j+B_j]$. Prefer $i$ to $j$ with certainty only if the upper end for $i$ is below the lower end for $j$ by a numerical margin. If a solver reports full objectives, subtract the same parent paid cost from both and do not charge the action twice. Overlap means unknown. A time limit, an unverified solution or an invalid dual bound supplies no certificate.

**Path consistency.** For two actions legal in both orders and identical residual constraints, the two routes reach the same $U'$ and pay the same total. Thus

$$r(U,i)+r(T(U,i),j)=r(U,j)+r(T(U,j),i).$$

This holds even for suboptimal paths. With a shared scalar potential on exact states it is an algebraic identity, so adding it as a loss teaches nothing. With a recurrent predictor, compare its *endpoint rankings* on a shared eligible set to a grounded reference. Do not force equality of hidden tokens when basis selection, masks, remaining budget, cuts or continuation history differ. A small consistency error can coexist with two equally wrong predictions. [Path Consistency Learning](https://arxiv.org/pdf/1702.08892) derives a different identity for entropy-regularized control.

## 3. Does the distinction matter in this repository?

**Yes, even on the easy benchmark.** [Collection](../../tools/imagined_dive.py#L106-L141) uses a mixed policy to visit states. [Training](../../tools/imagined_dive.py#L167-L186) puts equal probability on fractional candidates included in one root solution and zero elsewhere. This is a valid membership task. Interpreting the probabilities as good next fixings requires additional evidence.

| CPU diagnostic | Observation | Interpretation |
|---|---|---|
| 100 small instances, exact residual DP | 14,848 subsets checked. On 107 retained states still within the selected optimum, every marked action had zero regret. | Positive augmentation has a sound domain. |
| Same paths, after a deviation | 32 of 43 retained states had a strictly worse marked action than an unmarked one. On 10 all marked actions had positive regret. | There can be a conflict even without ties or imperfect references. |
| Reconstructed collector on 30 easy evaluation instances | 391 of 744 retained states left the reference cover. In 21 of 25 eligible instances a single late probe exhibited a strict reversal. | The failure also occurs at 200 × 400. This purposive sample cannot estimate training-label error. |
| Small problems, comparing two objectives | Best permanent first choices and best choices under LP continuation plus unrestricted repair were disjoint in 9 of 150 decisions. | Even exact permanent labels can miss the deployed objective. |

See [protocol, raw records and caveats](optimality-audit.md). These counts identify a defect in the *interpretation of the target*. They do not measure how often the fitted head follows these preferences or explain a particular gap. Existing cached rows lack the prefix and candidate IDs needed for a direct retrospective audit.

### How much of the transition must be right?

The [transition](../../bnb_wm/model/dynamics.py#L98-L135) predicts global and per-variable changes. The [horizon experiment](../../tools/imagined_dive.py#L304-L352) follows the freshly encoded head's path and compares predictions on identical current LP candidates. Ratios below one beat reusing root embeddings in mean squared error. Agreement uses the re-encoded head as teacher, which can itself make poor decisions.

| Tier, step (survivors) | Global error ratio | Candidate error ratio | Rank correlation, imagined / copied | Top choice agreement, imagined / copied |
|---|---:|---:|---:|---:|
| [Easy](../../results/imagined_dive/horizon_easy.md), 1 (30) | 0.93 | 1.05 | .950 / .959 | .23 / .37 |
| Easy, 16 (27) | 0.14 | 1.25 | .322 / .577 | .00 / .07 |
| [Medium](../../results/imagined_dive/horizon_medium.md), 1 (15) | 0.26 | 0.74 | .954 / .957 | .27 / .60 |
| Medium, 16 (15) | 0.17 | 0.79 | .531 / .752 | .07 / .07 |

On medium the transition beats copying on **both** embedding errors at step one, yet loses on top choice agreement. Measure the cost of disagreements. Two nearly tied actions can have different indices at negligible cost.

| Existing method | [Easy](../../results/imagined_dive/easy_reencode.md) mean gap / seconds | [Medium](../../results/imagined_dive/medium_reencode.md) mean gap / seconds |
|---|---:|---:|
| Largest fractional LP value | 2.78% / 0.088 | 1.69% / 0.430 |
| Copy root | 4.20% / 0.139 | 5.94% / 0.797 |
| Imagine from root | 11.38% / 0.315 | 17.16% / 1.213 |
| Refresh every two steps (R2) | 1.52% / 0.672 | 4.30% / 7.168 |
| Re-encode each step | 1.69% / 1.039 | 5.09% / 13.549 |

Easy references were proved optimal. Medium references were feasible SCIP incumbents. R2 minus full encoding is −0.17 gap points on easy (paired 95% bootstrap interval −0.78 to +0.45) and −0.79 on medium (−2.14 to +0.46). Both intervals include harm and improvement. Neither establishes equivalence. R2 is about 7.6× and 16.7× slower than LP diving on these runs. These are single dives, with no equal-time win established.

All these [modes](../../tools/imagined_dive.py#L214-L253) re-solve the LP at every step. R2 reduces **GNN calls**. The current code even predicts an embedding immediately before discarding it at the next refresh. Skip unused updates for a fair optimized timing. The corrected [job 021](../../jobs/queue/021-dive-dynamics.sh) targets transition training. Its protocol fixes a separate shared-root action bug. It does not change the scoring head's membership objective.

## 4. A minimal experiment sequence

**First isolate the effect of dynamics, without retraining.** Freeze head, checkpoint, mask, tie-breaking, LP refresh, stopping rule and repair. Compare R2 to **copy-R2**. Both re-encode on steps 0, 2, 4, … . On odd steps the control reuses the latest embeddings with the new LP mask. The treatment applies exactly one transition. Root-only copying goes stale for the whole dive and answers a different question. Conduct both a shared-prefix diagnostic and paired autonomous dives, which may diverge after their first different decision. Repeat with the corrected dynamics checkpoint when available. The original scoring head weights were not identified in this checkout, so this is a proposed control.

**Then improve the scorer if real encodings still lose.** Follow the counterfactual approach in [AggreVaTe and LOLS](optimality-literature.md#6-decision-focused-ranking-and-counterfactuals). Keep the encoder fixed and train only one direct scoring head at first.

1. Split by instance. Collect states from both LP and learned trajectories. Save instance hash, ordered locks, LP state or deterministic replay information, candidate IDs, prefix depth, reference status and remaining budget.
2. For a small pilot take the union of the LP pick, head pick, cheapest cost per newly covered row and a random eligible alternative. Deduplicate. Log the shortlist and fraction of candidates covered. On a small subset score all candidates to measure shortlist bias.
3. Force each candidate from the **same** parent. Continue with the same deterministic LP rule, same remaining step cap and the same [unrestricted repair](../../tools/dive_baselines.py#L41-L65). Record verified final total $F_s(j)$, including any deletions. Do not add $c_j$ again. Label timeouts separately. These are policy-specific estimates. Recheck transfer under learned continuations.
4. For higher-is-better logits $f$, take pairs with $F_s(i)+\epsilon<F_s(j)$. Minimize the per-state weighted mean of $\log(1+\exp(f_j-f_i))$, using $w_{ij}=(F_s(j)-F_s(i))/\max(1,|F_s^{best}|)$ and dividing by the state's total pair weight. Skip ties and states with no informative pair. Average states within each instance before averaging instances. Compare to membership CE using the same states, capacity and data budget. Report label-generation time.
5. Score top-choice excess cost $F_s(\hat j)-\min_{j\in K_s} F_s(j)$ on each evaluated shortlist $K_s$ with the pick included. Report full-mask results separately. If real-encoding performance improves, train the one-step transition through the **frozen** improved scorer on those same next-state comparisons. Compare with direct scoring, copy-R2 and ordinary embedding training. This targets action discrimination without needing an extra online search.

**Only if needed, add one graph update.** Maintain exact uncovered bits and residual gains $d_k=|U\cap C_k|$. For choice $j$, subtract $|U\cap C_j\cap C_k|$ from each $d_k$ before clearing the covered rows. Scatter through newly covered rows to incident columns. Each row is removed once, so total incidence updates per monotone dive are linear in the number of nonzeros, excluding candidate scans, LPs and repair. Feed these features to the *same* scorer on both arms before testing learned residual corrections. The graph can cheaply track coverage. Dual prices, fractional LP values and rankings may change globally. No such exact update for them follows.

**Decision rule.** Require better verified incumbent quality at a predeclared equal wall time or faster time to a common feasible target, paired on fresh instances. Count inference, LPs, repair and failed attempts. Allow strong classical baselines to spend the same budget on useful restarts or improvement. Report feasible rate, gap over time, timeouts, paired intervals and computational cost by tier. If R2 cannot beat copy-R2, leave dynamics out of deployment. If both lose to LP diving on medium, retain the classical dive there. Only then test whether supplying the winning incumbent reduces time to proof in the unchanged hybrid. The existing [fresh hybrid result](../../results/v3_branching/easy_fresh_summary.md) stands independently (29/30 faster than PC-0, shifted time ratio 0.48).

**Scope.** This research adds no inference code, training run, solver option or lab job. The graph identities are derived here for the stated assumptions. The experiments below the model level are diagnostic. No paper or audit establishes a speedup from the proposed loss.
