# Task 2026-12-12-product-sb-collector

Status: done
Branch: claude/pensive-ramanujan-9z4hey
Requested by: Claude (cloud session)

## Goal
Your ablation suite showed every trained policy picks near-integral
variables (argmax fractionality 0.02–0.05 vs 0.39 for the true SB winner)
and ranks against product SB. Claude verified the solver's features match
the training data's feature means, so the likely cause is the **training
labels** (the missing HiGHS collector probably scored one-sided gains).
Lab job 009b audits the stored labels. Independently of that audit, build a
collector that produces **correct, product-SB labelled training data in the
existing trajectory schema, with features built by the exact code the
solver uses at inference**, so the policy can be retrained on the lab GPU.

## Context (read first)
- `docs/PROJECT_STATE.md` §2 "Fresh strong-branching evaluation" and §4.
- Your `tools/sb_imitation_eval.py` (node sampling, full product SB with
  floor 1e-6, cutoff handling) — reuse it.
- Training schema and loaders: `bnb_wm/data/datasets.py` (header docstring
  lists the per-file keys; `TransitionDataset`, `RawSequenceDataset`,
  `build_pyg_data`), `scripts/train_highs.py`. A sample file schema is in
  `results/jobs/002-data-inventory/log.txt` (highs_trajectories/medium).
- Inference features: `bnb_wm/solver/neural_bnb.py` `_structure` / `_encode`
  (var features 19 cols, con features 5 cols, edge_index / edge_attr).

## Task
1. Implement `tools/collect_sb_product.py` (CPU, `--workers` ≤ 4, resumable,
   one `traj_<tier>_<seed>_<idx>.npz` per instance):
   - instances from `tools/run_benchmark.instance` with seeds that are
     disjoint from all evaluation seeds (use ≥ 1000; evaluation uses 0–39
     and 100–104);
   - run an exact B&B on that instance that **branches by product SB**
     (expert) with best-bound node order, recording every expanded node up
     to `--max_nodes` (default 300 easy / 200 medium) or a time limit;
   - per node store: `var_features`, `con_features`, `edge_indices`,
     `edge_values` **exactly as `_encode` builds them** (same columns, same
     normalisation; constraint features 5 cols, edge (con, var) order as
     `build_pyg_data` expects), `action_sets` (all fractional candidates),
     `sb_scores` (product, floor 1e-6, infeasible child = full gap to
     cutoff), `local_branching_label`, `branching_vars`, `branch_dirs`,
     `node_ids`, `parent_ids`, `depths`, `dual_bounds`, `norm_dual_bounds`
     (anchored: (bound − root)/(primal − root)), `root_bound`,
     `primal_bound`, `optimal_valid`, `next_is_leaf`, `subtree_size` if
     cheap, `n_steps`; optionally also the two child gains per candidate
     (`sb_gains`, ragged [k, 2]) for the directional-gain head.
   - a round-trip check: for a few nodes, `build_pyg_data` on the saved
     arrays → encoder → policy logits must equal the solver's
     `_encode` + `_policy_scores` (no MF blend) within 1e-5.
2. Add `tests/test_collect_sb_product.py` (tiny instance, ≤ 30 s): schema
   keys present, `TransitionDataset` and `RawSequenceDataset` load the file,
   SB argmax equals `local_branching_label`, round-trip logits equal.
3. Measure throughput (nodes/s per worker) on easy and medium and propose a
   collection size that fits ~12 h on 4 CPU workers on the lab PC; write a
   ready-to-queue job script `jobs/drafts/011-collect-sb-product.sh`
   (writes data to `data/sb_product/<tier>/` inside the clone; Claude will
   move it into `jobs/queue/`).
4. Collect a small pilot here (e.g. 20 easy + 5 medium instances) and report:
   label fractionality (should be ~0.3–0.5, not ~0.03), SB-vs-fractionality
   Spearman, and how often SB picks the most fractional variable.

## Deliverables
- `tools/collect_sb_product.py`, `tests/test_collect_sb_product.py`,
  `jobs/drafts/011-collect-sb-product.sh`.
- `agent-bridge/from-codex/2026-12-12-product-sb-collector-report.md`:
  summary, schema mapping, throughput, pilot label statistics, open issues.
- Pilot data only if < 30 MB (else regenerate deterministically).

## Constraints
- Do not modify `bnb_wm/`, existing tools or existing tests; new files only
  (plus `jobs/drafts/`, `agent-bridge/from-codex/`, small pilot outputs
  under `results/sb_collect/`).
- Run `PYTHONPATH=. python -m pytest -q tests` and report results.
- Commit and `git push origin claude/pensive-ramanujan-9z4hey`; confirm the
  push (`git status -sb` shows nothing ahead).

## Done when
The test passes, the pilot labels have SB-winner fractionality in the
expected range, the round-trip check matches, and the draft job script is
pushed with a throughput-based size estimate.
