# Pre-registration — static near-tie / LP-work screen (A-3 states)

Written 2026-12-29, before any run. The user requested it after the Codex
review `2026-12-29-wm-formulation`.

## Question
At A-3's own deep decisions, do near-tied strong-branching candidates differ in
the simplex work of their two child LPs? Is the difference large, frequent and
stable enough that a cost-aware choice could matter? This screen is static:
it changes no decision. A solver experiment is only *proposed* on a pass.

## Design (`tools/neartie_screen.py`, analysis `tools/neartie_screen_analyze.py`)
- **Trajectory:** A-3, unchanged, on medium instances, 2,000 nodes.
  - Probes run on an isolated, cleared HiGHS instance.
  - On the first seed, the trajectory is checked against a plain A-3 run
    (nodes, bound, LP iterations must be identical).
- **Instances:** fresh 750100–750109, index 0. Unused so far; 760000+ stays
  reserved.
- **Eligible node:** depth > 3 (A-3's scorer region) and ≥ 2 fractional
  candidates.
- **Probes at every eligible node:** for A-3's top-5, both children warm from
  the node's actual optimal basis (h1). From these: gains (capped, floored as
  in the solver's product SB), simplex iterations and seconds.
- **Every 10th eligible node, extra probes:**
  - h1r: identical repeat;
  - h2: parent re-solved cold in the probe instance, children warm from that
    basis;
  - h3: children cold.
- **Every 20th eligible node:** product SB over all candidates, for A-3's SB
  regret.
- **Realisation:** the real children of A-3's choice — whether and when they
  are processed, and their real LP iterations.
- **Controls:** one process, all libraries at 1 thread, sequential, run only
  after the PC-0/SCIP revalidation has finished.

## Definitions
- P_j = product of the two child gains.
- Work W_j = iterations(up) + iterations(down); seconds likewise.
- T_τ = A-3 top-k candidates with P_j ≥ τ · max_topk P.
- Choices:
  - S = argmax P;
  - K = argmin W over T_τ (ties broken by P, then A-3 order);
  - J = uniform over T_τ (expected value);
  - A-3 = top-1.
- τ = 0.95 is primary; 0.90 and 0.85 are exploratory. Top-5 is primary;
  top-2 is reported.
- Aggregates are sums over **all** eligible nodes, so zero-saving nodes are
  included. Instance-level figures are also given.

## Headroom gate (top-5, τ = 0.95; all must hold)
1. K ≠ S on ≥ 10% of eligible nodes.
2. Aggregate child-LP iteration saving of K vs S ≥ 5%, **and** of K vs J
   ≥ 5%. The second shows that the work preference, not tie perturbation,
   carries the saving.
3. Saving vs S ≥ 5% on ≥ 7/10 instances.
4. Stability:
   - the cheapest choice is unchanged on the identical repeat (h1r) at
     ≥ 95% of sampled tie nodes;
   - it is unchanged under the alternative parent basis (h2) at ≥ 80%.
   - h3 (cold) is reported, not gated, because the solver always warm-starts.

Also reported, not gated:
- LP-time savings;
- the saving as a share of total trajectory LP work;
- the saving weighted by whether the real children are processed by 2,000
  nodes;
- probe-vs-real iteration agreement;
- A-3's SB regret, and S/K regret on full-SB nodes;
- the quality–work trade-off (τ sweep 1.0 → 0, and a log-quality − λ·log-work
  family);
- within-node Spearman(P, work).

## Decision
- **Pass:** propose (not launch) an all-deep-node solver experiment with
  A-3, exact SB, cost-aware SB (K) and random near-tie (J). Use controlled
  timing, with a probe-subtracted optimistic clock reported separately.
- **Fail:** the cost-aware hypothesis is dropped for this instance family.
  No training either way.

## Supplement (added 2026-12-29, after the 1-seed smoke test, before any full-run data)
Prompted by the smoke test's probe-vs-real Spearman of 0.11. Analysis only, on
the recorded data, with the screen unchanged (`tools/neartie_fidelity_analyze.py`):
- probe vs real child work by depth, by up/down, and by the delay before the
  real solve;
- identical-repeat (h1r), alternative-basis (h2) and cold (h3) agreement;
- seconds vs iterations as the cost proxy;
- up-vs-down work-order agreement.

**Classification rule.** If the probes are reproducible but fail to predict
real work (Spearman < 0.5), a failed deployment gate is **inconclusive** about
real child-work savings, not evidence that no headroom exists.

**Root cause found during the smoke test.** `lp_backend.solve` calls
`h.setBasis(list, list)`. highspy only accepts a `HighsBasis` object, so the
call raises a TypeError, and a bare `except` swallows it.

- **Probes:** they run on a cleared instance and are therefore always cold
  solves. This is why h1, h2 and h3 are identical.
- **Real children:** they start from whatever basis the persistent instance
  last held, i.e. the previously processed node, not the parent.
- **Effect on this screen:** its work numbers measure cold-start work. Its
  gate result is therefore inconclusive about warm-start child work by
  construction.

## Result (corrected warm start, 2026-12-29; `neartie_medium.jsonl`, `_analysis.txt`, `_fidelity.txt`)
- 10/10 instances, 19,850 eligible deep nodes, no thread violations. Probes
  don't change the A-3 trajectory (checked on 750100).
- **Fidelity is good, so the result is conclusive:**
  - probe vs real child iterations: Spearman 0.991 (0.99 on every instance),
    median ratio 1.00;
  - up/down order agreement 98.5%;
  - h1r 100%, h2 92.1%.
- **Gate (top-5, τ = 0.95): FAIL.**
  1. K ≠ S on 9.6% of nodes (needs ≥ 10%): fail.
  2. Saving K vs S 1.16%, K vs J 1.09% (needs ≥ 5% each): fail.
  3. ≥ 5% on 0/10 instances (needs 7): fail.
  4. Stability: h1r 100%, h2 92.1%: pass.
- Exploratory thresholds also stay below 5%: τ = 0.90 gives 2.4%, τ = 0.85
  gives 3.8%. The top-2 set is smaller still (0.56% at τ = 0.95).
- LP-time savings are about half the iteration savings (0.57% at τ = 0.95).
  The (S − K) saving is 1.2% of main-trajectory LP time.
- **Decision (as pre-registered):** the cost-aware near-tie hypothesis is
  dropped for this instance family. No solver experiment proposed.
- Noted, not gated:
  - exact SB over A-3's top-5 cuts SB regret from 0.210 to 0.041. That is a
    decision-quality difference, not a work difference.
  - iterations are only a moderate time proxy (Spearman 0.64–0.67).
  - cold children (h3) give a near-random work order (Spearman 0.02), so the
    work order depends on the warm basis.
