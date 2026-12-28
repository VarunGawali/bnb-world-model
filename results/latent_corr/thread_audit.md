# Thread-oversubscription audit of timing-dependent results (2026-12-29)

Nothing has been rerun yet. This file only identifies which results are affected.

## The mechanism (verified in the cloud, 4 CPUs)

NumPy uses OpenBLAS (scipy-openblas 0.3.34). OpenBLAS starts one thread per
core when NumPy is imported, unless `OPENBLAS_NUM_THREADS` or
`OMP_NUM_THREADS` is already set at that moment. `torch.set_num_threads(1)`
limits only PyTorch's own thread pool.

Probe: count threads after a NumPy and a PyTorch matmul in a worker.

| Worker | Threads | Torch threads |
|---|---|---|
| Plain worker | 7 | 4 |
| `run_benchmark` worker (`_init_worker`) | 4 | 1 |
| Either, with env limits set before start | 1 | 1 |

So `run_benchmark._init_worker`'s `os.environ.setdefault("OMP_NUM_THREADS", "1")`
does not take effect: `numpy` is imported when the module loads (line 39),
before the initializer runs. Every multi-worker run therefore had
4 × (1 + 3 OpenBLAS) threads on 4 cores. On the lab PC, OpenBLAS sizes its
pool to that machine's core count, so it is oversubscribed in the same way.
How much that slows things there is unknown.

The effect is largest for code that makes many small NumPy/BLAS calls per
node, such as `tight @ A_bin` in the feature builder. Pure-LP code paths
(HiGHS, PC-0) are hit less.

Measured on dev instance 750050, 600 nodes, 4 concurrent copies:

| Arm | Default threads | All 1 thread | Alone |
|---|---|---|---|
| Anchor scorer | 105–109 s | 36–45 s | 32 s |
| Hybrid | 62–64 s | – | 38 s |

## Affected results

| Result (state-doc entry) | Tool / thread config | Where | Affected? |
|---|---|---|---|
| CPU test 5, registered wall-clock endpoints | `latent_prop_solver.py`, torch=1 only, 4 workers | cloud | **Yes, invalid as a timing result.** Node-/LP-matched endpoints unaffected (deterministic). Superseded by test 5b. |
| Macro-action: "encoder = 89% of P3 wall", matched-wall ranking (P2 best), wall times 44–838 s | `macro_action.py`, torch=1 only, 4 workers | cloud | **Yes, high.** Matched-node ranking unaffected. |
| Phase A cost model, refresh costs (+126/+59/+22/+9 ms) and break-even ≈ 21–24 ms/node | `latent_prop_offline.py`, torch=1 only, 4 workers | cloud | **Yes, high.** Recompute from 5b profile. |
| Step 1 / Stage B head ms/step (0.25–2.9 ms) | single process, `latent_corr_fit` / `stageB` eval | cloud | Probably low: measured in isolation. Check against the 5b profile. |
| Hybrid vs PC-0 / SB / MF tables (easy 2×, medium 300 s proven gap) | `run_benchmark.py`, torch=1, OpenBLAS unlimited, 4 workers | cloud and lab | **Yes, moderate.** All rows share the harness, but per-node NumPy work differs by row (neural rows build features). Easy time-to-optimality ratios and medium equal-time gaps need a check. |
| vs SCIP (easy 0.47×, medium proven gap) | `run_benchmark.py`; SCIP `parallel/maxnthreads 1`; our rows and SCIP ran at different times, 4 workers each | cloud | **Yes.** Our rows ran oversubscribed. SCIP's own threading is limited, but its process has the same unlimited OpenBLAS (little NumPy use). Direction of bias unknown; check thread config and rerun a subset. |
| Root dive inside the hybrid vs SCIP (medium, 300 s) | `run_benchmark.py` | cloud | Yes, as above. |
| Diving pilots (greedy / rounding / LP dives, different budgets) | `dive_baselines.py`, no thread limits, 4 workers | cloud | Timings affected; quality metrics unaffected. |
| GPU equal-time dive test (job 020b) | `imagined_dive.py`, torch=1 only; both methods in one process | lab | **Check.** Each comparison used one process, so both sides shared the contention, but LP dives (NumPy-heavy) and GPU encodes are hit differently. |
| Cut-mode timing (separation 73.5 → 2.8 s, Gomory 46% slower) | `run_benchmark.py` | cloud | Yes, moderate (ratios). |
| Offline accuracy, SB regret, recovery, agreement, dynamics checks | any | any | No. Deterministic, no timing. |
| Fixed-node / matched-LP-work comparisons | any | any | No, provided deterministic replay matches (checked in 5b). |

## Proposed order (not started)

1. Fix the harness: set all thread variables at the top of each entry point,
   before NumPy and PyTorch are imported. HiGHS `threads = 1`.
2. Re-time the macro-action arms and the Phase A cost model from the 5b
   profile. No new solves are needed for the break-even calculation.
3. Rerun a small controlled subset of the main hybrid-vs-PC-0 and vs-SCIP
   tables (for example easy 10 instances, medium 5) to see whether the
   headline ratios move.
4. Lab results: ask for `nproc` and the thread environment of the lab
   runner before deciding.
