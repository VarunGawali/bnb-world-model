# Stage 2A/2B — simplex response, interactions and two-step planning (pre-registration)

Written 2026-12-30, before any Stage 2 data. Approved by the user on the same
day, with the requirement that every prediction target names the mechanism by
which it could lower the solver's time-integrated gap. Static screen: no
training, and no change to the solver's decisions.

## Data

- Medium (500×1000), seeds **750470–750473**. A search of the repository found
  no earlier use of these seeds.
- A-3 runs unchanged to 2,000 nodes (parent basis, one thread). A trajectory
  check runs plain A-3 on the first seed and must reproduce its nodes, bound
  and LP iterations.
- Sampled parents: every 60th eligible node (depth > 3, ≥ 3 fractional
  candidates), at most 32 per instance (128 in total).
- At each sampled parent P (`tools/stage2_screen.py`):
  - exact gains (up, down) of every fractional candidate;
  - one-row tableau estimates for A-3's top 3 and for every candidate, with
    their time;
  - for each of the six children of A-3's top 3:
    - the child LP;
    - A-3's ranking scored on the real child LP. This is the ceiling for a
      refreshed proposal, not something available before acting;
    - exact gains of every fractional candidate at the child.
- All probes run on the isolated probe HiGHS instance.

## Measures (`tools/stage2_analyze.py`)

Product score P = max(g_up, 1e-6)·max(g_down, 1e-6). Regret = 1 − P(choice)/max P.

### 2A — what can be predicted before acting

1. **Tableau one-step choice:** regret within A-3's top 3 vs A-3 top-1 and vs
   random. Report the fraction of A-3's regret captured, validity
   (tableau ≤ exact), log(exact/tableau) and time.
2. **Directional asymmetry:** tableau direction order vs the "up is larger"
   rule (pairs with |g_up − g_down| > 10% of the larger).
3. **Tableau as proposer:** best-exact regret within the tableau's top 3 vs
   within A-3's top 3, relative to all candidates.
4. **Interactions:** I(a,b) = g(b|a) − g(b) in the same direction, for
   shortlisted and for all b. Censored (capped) values are excluded. Report
   mean |I|, mean g(b|a), sign split and the share changing more than 2×.
5. **Follow-up decision at each child** (regret vs full child SB):
   - stale parent SB (additive forecast);
   - inherited shortlist plus exact;
   - A-3 refreshed top-1;
   - A-3 refreshed top-3 plus exact.

### 2B — two-step planning on A-3's top 3

- For candidate a and child c, the two-level gain is W_c = min over the two
  grandchildren after branching c on follow-up k. A closed or infeasible
  child counts as the cap.
- Score S2(a) = W_up·W_down (floored).
- The oracle uses k = the full child SB winner.
- Planners and their follow-up k:

  | Planner | Follow-up k | Information |
  |---|---|---|
  | refresh3 | best exact among A-3's refreshed child top 3 | child LP (ceiling) |
  | refresh1 | A-3's refreshed child top-1 | child LP (ceiling) |
  | inherit | best exact among the parent's other two shortlisted | child LP |
  | additive | best parent product among the other two; W_c = g_a + min g_k from parent gains only | parent only |

- Report each planner's two-step regret (vs the oracle) and one-step regret,
  agreement with the oracle, and random.

## Decisions (fixed in advance)

- **Q1, headroom beyond one-step SB:** PASS if SB3's mean two-step regret
  ≥ 0.07 (half of A-3's one-step top-3 regret on the near-tie panel, which
  gave Stage 1's +0.73 pts) and SB3 differs from the oracle on ≥ 20% of
  nodes. PASS → a solver-integrated two-step test (Stage 2C, needs separate
  approval). FAIL → planning stays one-step; dynamics targets focus on
  one-step counterfactuals.
- **Q2, value of successor prediction:** share of SB3's two-step regret
  recovered by refresh3, refresh1, inherit and additive.
- **Successor/interaction mechanism:** present only if refresh3 beats
  additive by ≥ 25% of SB3's two-step regret.
- **Tableau:** if it captures ≥ 50% of A-3's one-step regret at ≤ 1 ms, the
  tableau-plus-residual model has a direct mechanism and is the first
  objective to train. Below 50%, the residual is the learning target, and
  its size sets how much a learned model must add.

## Mechanism from each target to the time-integrated gap

| Target | Mechanism | Evidence needed |
|---|---|---|
| Directional child gains (objective 1) | better one-step choice → faster LB per node (Stage 1: +0.73 pts at 1,000 nodes) | tableau capture, residual size, ≤ 1 ms per node (break-even 0.086 pp per ms) |
| Decision-weighted ranking (objective 2) | same; concentrates accuracy on consequential nodes | training stage, not tested here |
| Successor proposals (objective 3) | only through two-step planning | Q1 PASS and refresh3 ≫ inherit/additive |
| Interactions / order consistency (objective 4) | only through two-step values | Q1 PASS and refresh3 beats additive by ≥ 25% |

n = 4 instances is a screen; nothing here is a solver claim.

## Command

```bash
export PYTHONPATH=. BNB_BASIS_MODE=parent
python tools/stage2_screen.py --seeds 750470 750471 750472 750473 \
    --out results/latent_corr/stage2_medium.jsonl --check_first
python tools/stage2_analyze.py results/latent_corr/stage2_medium.jsonl
```

## Addendum before any data (2026-12-30, user review of `39df1a5`)

Analysis only (`tools/stage2_analyze.py`). The screen, the data and the
pre-registered oracle, planners and gates are unchanged.

1. **Unresolved probes.** A parent is excluded from the paired two-step
   evaluation if any of its six children has an unresolved LP, or any
   unresolved grandchild probe. The excluded share is reported. Only
   certified closures (infeasible, bound ≥ U, integral) receive the cap, and
   their share is reported separately.
2. **Information levels of the additive control:**

   | Control | Information | Planner |
   |---|---|---|
   | Analytical additive | parent LP + tableau estimates (deployable) | `additive_tab`: W_c = t_a + min t_k, k = best tableau product among the other two shortlisted |
   | Exact additive | exact first-step gains (one-step oracle control) | `additive` (pre-registered) |
   | Refreshed planning | exact child and second-step LP responses | `refresh3` (pre-registered) |

3. **Crossed comparison**, on the common supported subset (follow-up
   candidates fractional at both P and the child). Coverage is the share of
   refreshed top-3 candidates with parent gains. A parent is excluded if any
   open child lacks support in either pool.

   | | Additive second gains (parent exact) | Exact second gains (child SB) |
   |---|---|---|
   | Inherited proposals | A | B |
   | Refreshed proposals | C | D |

   - Successor effect = ((A − C) + (B − D))/2.
   - Interaction effect = ((A − B) + (C − D))/2.
   - Both are measured in two-step regret against the pre-registered oracle.
4. **Supplementary oracle:** the follow-up k maximises the two-step objective
   directly (the weaker grandchild's gain) instead of the SB product. All
   planners are also scored against it, and the share of children where the
   two winners differ is reported. The pre-registered oracle and Q1 stay as
   defined; the supplementary results are secondary.

### Decision table (replaces the interpretation above where they differ)

| Finding | Research direction |
|---|---|
| One-step headroom confirmed, Q1 fails | directional LP-response dynamics |
| Refreshed proposals give the gain (successor effect) | successor-ranking prediction |
| Exact second gains give the gain (interaction effect) | action-conditioned residual dynamics |
| Both | shared multi-step latent transition |
| Tableau captures ≥ 50% of A-3's one-step regret at ≤ 1 ms | analytical transition + learned correction |

- "Gives the gain" means the effect is at least 25% of SB3's two-step regret
  on the crossed subset.
- Stage 2B measures improvement under the chosen planning objective only.
  Whether that improvement becomes faster proof progress in the solver is
  for Stage 2C (solver-integrated, needs separate approval).
