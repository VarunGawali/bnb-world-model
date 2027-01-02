---
name: run-benchmark
description: Run the CutWorld solver benchmark (tools/run_benchmark.py), analyse the JSONL output with paired statistics, and compare against the numbers recorded in docs/PROJECT_STATE.md. Use when asked to run, re-run, check or analyse benchmark results, ablations or a new checkpoint.
---

# Run and analyse the benchmark

Arguments (all optional, ask only if missing and not inferable): tier
(`easy|medium|hard`), seeds (default `0 2 3`), instances per seed, row group,
checkpoint path, output directory.

## 1. Check before running

- Read `docs/PROJECT_STATE.md` §2 for the current numbers to compare against.
- Groups in `configs/benchmark_rows.yaml`: `reference` (SCIP default, run
  first), `tables` (main table rows), `depth` (rollout-depth ablation),
  `cuts` (cut-selection ablation). Single rows: `--rows_include <names>`.
- Neural rows need `--checkpoint` (default
  `checkpoints/highs_retrain/phase4_final.pt`; it exists only on the GPU
  server). If it is missing here, say so and stop: do not substitute another
  checkpoint or run neural rows without one.
- Budgets: medium 300 s, hard 600 s per instance. Always `--dry_run` first and
  report the job count and worst-case wall time; get a go-ahead for anything
  over ~1 hour. Max 4 workers on the shared server.
- Results must map to one commit: `git status` should be clean.

## 2. Run (resumable — re-running skips finished jobs)

```bash
export PYTHONPATH=.
OUT=results/<run-name>; mkdir -p $OUT
python tools/run_benchmark.py --tier medium --seeds 0 2 3 --n_instances 10 \
    --group reference --workers 4 --out $OUT/medium_ref.jsonl
python tools/run_benchmark.py --tier medium --seeds 0 2 3 --n_instances 10 \
    --group tables --workers 4 --device cuda \
    --checkpoint checkpoints/highs_retrain/phase4_final.pt \
    --reference $OUT/medium_ref.jsonl --out $OUT/medium.jsonl
```

Run long jobs in the background and check on them; never sleep-poll.

## 3. Analyse

```bash
python tools/analyze_benchmark.py $OUT/medium_ref.jsonl $OUT/medium.jsonl \
    --baseline paper_policy --md $OUT/medium.md --csv $OUT/medium_instances.csv
```

Then:
- Check integrity first: any `status: crash` rows, infeasible incumbents
  (`diagnostics.incumbent_feasible == false`), or a row marked "optimal" with
  open nodes. Any of these invalidates the run — report it, don't tabulate.
- Report a short table: complete %, SGM nodes, primal gap, proven gap, primal
  integral, plus Wilcoxon p and bootstrap CI vs. the baseline.
- Compare with `PROJECT_STATE.md`: flag changes beyond noise (p < 0.05 or a
  CI excluding 1) as improvements or regressions, and name the likely cause
  (code change since the recorded commit, different checkpoint, budget).
- Remember: equal-time comparison; node counts are throughput, not tree size;
  SCIP node counts are not comparable to our harness.

## 4. Record

- Commit the JSONL and markdown with `git add -f results/<run-name>/` (results/
  is gitignored) and a message naming tier, seeds, rows and checkpoint.
- If the numbers supersede the recorded ones, update `docs/PROJECT_STATE.md` §2
  and add a line to its session log.
- Present results honestly: lead with what improved, never claim a method
  completes or beats a baseline unless the analysis shows it.
