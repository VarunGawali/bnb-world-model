# Architecture review of the four Codex proposals (2026-12-21)

Reviewer: Claude. Inputs: `algorithmic-reasoning-child-decisions.md` (22c50b1),
`graph-locality-and-cut-generation.md` (cd25ea1), the code at cd25ea1.
Nothing implemented; this is a decision document.

## 0. Status that constrains everything

- **The product-SB data has not been collected.** The lab clone has been stuck
  in a rebase since 2026-12-12 (fix: `git rebase --abort; git fetch;
  git show @{u}:fix.sh | bash`). Jobs 009c and 012–016 have not run. All new
  evidence comes from Codex's 25-file pilot (370 decisions, 345 edges,
  103 sibling pairs).
- **No model yet branches better than MF in the solver.** The v3 product-SB
  policy is the gate for every proposal below.

## 1. Verification

| Claim | Check | Verdict |
|---|---|---|
| Pilot statistics (88% candidate retention, 344/345 winner kept, 82/89 + 12/14 disjoint sibling winners, D = 16.8 / 12.0 points, nearby winners 39 vs 8) | Re-ran both reproduction snippets | Reproduced exactly |
| Slack after fixing: s̃ᵢ = sᵢ + A_ia(b − x_a); tight row: deficit x_a when b = 0, covered when b = 1 | Algebra | Correct (exact before re-optimisation) |
| Triangle: x₁+x₂+x₃ ≥ 2 closes 1.5 → 2 | ⌈d/2⌉ with d = 2, rhs (3+1)/2 | Correct (zero-half cut) |
| Commutativity of two fixings | F∩Bᵢ∩Bⱼ symmetric | Correct; only the optimal objective is invariant |
| Per-variable transition has no incidence/selected-column input | `_VarDynamics.forward`: MLP([h_j, z', a]) | Correct: column j learns its change only through h_j |
| Encoder ignores local bounds | `neural_bnb._structure/_encode`: cols 17/18 constant 0/1, vlb/vub unused | **Correct — a real state-representation gap** |
| Literature | Spot-checked the claims tied to our decisions (PlanB&B graph transition; Learn2Aggregate comparator = MIP separator; Li et al. "no cuts" on Set Cover) | Consistent with the cited sources as summarised; numbers not re-derived |

## 2. Where I disagree or add

1. **Disjoint sibling winners are expected, not evidence of a defect.** The two
   children are different LPs; CutWorld already conditions on direction. The
   open question is whether the next choice is *predictable from parent +
   direction*, which the pilot does not measure.
2. **The near/far asymmetry has a mechanical cause that supports the message
   idea.** Fixing up covers the tight rows, so neighbours fall to 0 and stop
   being candidates; fixing down leaves a deficit x_a that neighbours must
   fill, so they stay fractional. That is exactly what the exact slack update
   computes — a free, exact signal the current per-variable MLP cannot see.
3. **Ideas 1 and 3 are the same module.** The defensible part of "algorithmic
   reasoning" here is *exact, computable state updates* (bounds, residual
   coverage, post-fixing slack) given as inputs, not learning LP pivots or IPM
   traces (a different, costlier task). Merge them.
4. **Use bounds-based quantities for depth > 1.** Slack w.r.t. the parent LP
   x is stale after one step, but residual coverage from the fixings
   themselves (row already covered by a column fixed to 1; columns still
   available) is exact at any depth. Prefer it for rollouts and diving.
5. **Locality is partial.** Nearby columns carry only ~22% of LP movement;
   41% of newly fractional columns share no row with the fixed one. Keep the
   global route; messages are an addition, never a mask.
6. **Next-decision fidelity does not choose the current branch.** For
   lookahead branching we still lack heads that rank candidates *within* a
   node (size / cost-to-go: ρ 0.70 across children, 0.03 within a parent).
   Next-choice supervision is, however, exactly what **diving** needs: a dive
   is a chain of next choices with a direction. That is its natural home.
7. **Graph-guided zero-half seed selection targets a non-bottleneck.** Our
   separator already costs 0.03 s per call on medium (0.25 s per instance at
   the root). The cut bottlenecks are (a) few violated odd sets on medium
   (≈ 0.3% root gap) and (b) LP growth from cuts in the tree. Learn2Aggregate's
   gains are against an expensive MIP separator and do not transfer. Defer.
   A stronger use of the same graph: **local zero-half cuts in subtrees**
   (rows shrink after fixings to 0, creating new odd sets), valid only in the
   subtree — but this needs local-cut support in the solver. A when-to-cut
   trigger (cuts paid off on instances needing > 10 s) is cheaper.

## 3. Proposed single architecture (minimal)

```
features (+ local bounds in cols 17/18)  →  GNN encoder  →  product-SB policy   (branching, policy-only)
                                              │
                         exact post-fixing messages (2 scalars / column, sparse)
                                              ↓
                   dynamics: L_dyn + λ · CE(policy(imagined child), child SB)
                                              ↓
          imagined diving: k imagined fixings between real LPs, exact coverage
          tracking, greedy repair → incumbent (primal gap under a budget)
cuts: root zero-half (+ optional growth trigger); no learned cut selector
```

Dynamics earns its place in two measurable ways: (a) as a training-time
auxiliary that improves the policy (joint vs no-dyn, no inference cost), and
(b) at inference in imagined diving (better incumbents per second). Lookahead
branching is not claimed until within-node work heads exist.

**Drop from the claimed architecture** (keep code, report as limitations):
attention cut scorer (no headroom), rollout branching mode, value / size /
cost-to-go heads in branching (blind within a node), reward / dyn_bound heads
except as training signals.

## 4. Minimal ablations (one change each)

| # | Comparison | Metric | Data / cost |
|---|---|---|---|
| A0 | v3 product-SB policy vs MF vs old policy | fresh-SB loss; easy time to proof; medium gap at 300 s | 009c → 012, 016 |
| A1 | joint vs no-dyn Phase 4 (same data) | same as A0 | 014 vs 015 (queued) |
| A2 | child-policy loss λ > 0 vs 0 | next-choice SB regret on held-out edges; parent-copy floor, real-child ceiling; swapped-direction test | loader change; child SB from collector |
| A3 | exact messages on vs off (λ fixed) | as A2 + time per transition | small module |
| A4 | imagined diving k ∈ {1 (all real LPs), 4, ∞} vs none | time to first feasible, primal gap and primal integral at fixed budget, GNN time charged | CPU-feasible on easy / medium |
| A5 | no cuts vs root zero-half (vs trigger) | easy time to proof; medium certified gap | exists for MF; repeat under the v3 policy |

Gates: A0 must beat MF before A2–A4; A2 must beat the parent-copy floor
before A3/A4; equal-time solver comparisons decide deployment.

## 5. Compatibility with v3

- Collector captures `_encode` exactly → **fix local-bound features before
  job 009c runs**, otherwise re-collect (≈ 10 h) later.
- Child-policy targets: each expanded child stores its own SB vector and
  `parent_ids` → derivable offline; only expanded children (prefix-biased,
  depth ≤ ~9). Diving needs deeper, policy-generated states eventually.
- Messages: computable from stored tight flags, x and edges.
- `RawSequenceDataset` must carry child score vectors aligned by column ID and
  gather all of P for the read (Codex's note), separate from the random
  reconstruction subset.
- Overhead: messages O(nnz of incident rows); child-policy read adds one
  policy call per transition in training only.

## 6. Failure modes to watch

- Dynamics learning to "fool" the frozen policy reader → keep L_dyn, check the
  real-child reader and the swapped-direction test.
- Inherited-mask staleness compounds in deep dives → real LP every k steps.
- Small, dependent samples (99 parents, 103 pairs): use instance-clustered
  intervals; decide on fresh instances only.
