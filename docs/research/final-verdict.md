# CutWorld — final scientific verdict and production configuration (2 January 2027)

## Production configuration (unchanged)

**A-3 + periodic diving** (`A3dive`):
- v3 policy at depth ≤ 3, fixed-anchor direct scorer below;
- root LP4 dive plus one dive every 200 nodes (≤ 10% of time);
- exact HiGHS B&B, parent-basis warm starts.

Hard-tier claims (600 s) all pass against SCIP (`PROJECT_STATE.md`).

## What the world-model programme established

| Question | Verdict | Evidence |
|---|---|---|
| Does exact one-step strong branching have headroom over A-3? | **Yes** | +0.50 to +0.75 pts at 1,000 nodes, 8/8 on three fresh panels |
| Can a learned predictor capture it in the solver? | **Partly**: DP passes the quality gates (+0.39, 8/8, 52% of headroom) | `dp-confirmation.md` |
| …at acceptable cost? | **No**: 1.58 ms per node; loses at equal wall time (−0.67) | same |
| Does an action-conditioned world model beat a matched direct predictor? | **No**, within every tested design | Stages 3B, 3E, 5 (EW 21% vs DP 45% offline), 6 |
| Cuts (Path E) | parity cuts deprioritised; losses mostly encoder interference (hidden cuts restore baseline), no cut benefit | E3, E3.1 |
| Warm starts (Path B/D) | parent basis already best among available bases | B + D |

## Positive findings to keep

- An exact LP-response decomposition, verified on 595,500 children, and
  its economic concentration (about 17 entities carry 90% of the gain).
- Relative (centred log-product) supervision lifts learned ranking.
- LP-entity / replacement-pressure information lifts a direct predictor
  from 17% to 45% offline, and gives a fresh-instance solver gain at fixed
  nodes.
- Cut rows disrupt a policy trained without them (45–60% top-1 changes).
  Graph-changing interventions need cut-aware representations.

## Future work

- A cheaper DP: feature trimming or sparse/cached entity features, to
  bring 1.58 ms under about 0.5 ms. That is the clearest path to a
  practical equal-time gain.
- Cut-aware (graph-changing) world models.
- Learned basis modifications with cost-aware abstention.
