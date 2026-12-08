# CV points (revised 2026-12)

Every number traces to the corrected results in `docs/PROJECT_STATE.md` §2.
Removed from the old version: the unverified "260x lower per-node branching
cost" claim, "Pointer-Network" (the policy is a gated attention score), and
"being prepared for publication" (now: preprint in preparation).

**CutWorld: A Latent Dynamics Model for Unified Branch-and-Cut Control**
*Supervisor: Prof. Hariprasad Kodamana*
Developed a neural-guided, exact Branch-and-Cut solver for Mixed-Integer
Programs using graph neural networks and a learned world model.

- Architected a multi-head world model: bidirectional GATv2 encoder over
  constraint–variable graphs with a cross-attention readout, attention-based
  branching policy, value/subtree/cut heads, and a causal Transformer dynamics
  model that predicts child states in latent space without LP solves.
- Trained via a four-phase curriculum (imitation of strong branching, value,
  dynamics, joint fine-tuning) on solver trajectories from ~6K Set Cover
  instances across three difficulty tiers.
- Built a certified, solver-exact B&C benchmark harness on HiGHS (parallel,
  resumable, independent solution checks, paired Wilcoxon tests, bootstrap CIs
  over 45 instances); identified and fixed a cumulative LP time-limit bug that
  produced false "solved" results.
- The learned policy blended with fractionality significantly outperforms pure
  imitation (29/30 and 15/15 instances, p ≤ 1e-4) and, on 1000×2000 instances,
  finds better solutions than SCIP and all strong-branching variants at equal
  time (1.69% vs 2.07–2.86% primal gap). Preprint in preparation.

Interview notes: lookahead does not help yet — Phase 4 has no dynamics loss and
the value-consistency term flattens candidate values (fix = one retrain).
SCIP is better on the medium tier; comparisons are at equal time.
