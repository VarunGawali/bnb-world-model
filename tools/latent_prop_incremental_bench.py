"""
CPU microbenchmark: incremental (cached-state) latent propagation vs the
registered candidate-only replay from the depth-6 anchor (test 5b profile:
P4 spends ~16 ms/deep node re-rolling the whole path).

Variants per arm (P3 copy+G, P4 pretrained dyn+G, P5 new transition+G):
  replay      candidate rows only, replayed from the anchor at every node (registered)
  inc32       every processed deep node caches full-variable corrected h (fp32), z, tokens;
              a child advances exactly one step; parent freed after both children
  inc16       same, cached h stored in fp16
  verify32/16 run both on the same tree (branch on replay), log choice agreement and
              max |logit difference| on the candidates
Controlled: one process at a time, all libraries at 1 thread, same warm-up.
Dev instances only (default 750050, 750051) — not the test set.

python tools/latent_prop_incremental_bench.py --out results/latent_corr/incremental_bench.jsonl
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse, json, time
from multiprocessing import get_context
from pathlib import Path

VARIANTS = {"replay": (None, False), "inc32": ("fp32", False), "inc16": ("fp16", False),
            "verify32": ("fp32", True), "verify16": ("fp16", True)}


def _run(job):
    import resource
    import numpy as np
    import torch
    from bnb_wm.threads import torch_threads, runtime_info, check
    torch_threads(1)
    from tools.latent_prop_solver import make_solver, CKPT
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    seed, arm, var, nl = job
    inc, verify = VARIANTS[var]
    model = load_model(CKPT)
    A, b, c = instance("medium", 750050, 0)
    make_solver(model, arm, 10, 60, inc=inc, verify=verify).solve(A, b, c)       # warm-up
    A, b, c = instance("medium", seed, 0)
    s = make_solver(model, arm, nl, 3600, inc=inc, verify=verify)
    t0, c0 = time.perf_counter(), time.process_time()
    r = s.solve(A, b, c)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    ti = runtime_info(highs=s._lp._model)
    v = np.array(s._ver) if s._ver else np.zeros((0, 2))
    lb = [(t, n, lbv) for t, n, ub, lbv, op in (r.diagnostics or {}).get("trace", [])]
    return dict(seed=seed, arm=arm, variant=var, nodes=int(r.n_nodes), wall=wall, cpu=cpu,
                bound=(r.diagnostics or {}).get("global_lb"), deep_nodes=s._nprop,
                prop_ms=1000 * s._tprop / max(s._nprop, 1), prof=dict(s._prof),
                peak_state_mb=s._peak_bytes / 2 ** 20, peak_states=s._peak_states,
                live_states_end=len(s._state), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                agree=float(v[:, 0].mean()) if len(v) else None, n_verified=len(v),
                max_logit_err=float(v[:, 1].max()) if len(v) else None,
                p99_logit_err=float(np.quantile(v[:, 1], 0.99)) if len(v) else None,
                lb_at_nodes=lb[-1][2] if lb else None, threads_violations=check(ti), os_threads=ti.get("os_threads"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[750050, 750051])
    ap.add_argument("--arms", nargs="+", default=["P3", "P4", "P5"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--node_limit", type=int, default=1500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["arm"], r["variant"]) for r in map(json.loads, open(out))} if out.exists() else set()
    ctx = get_context("spawn")
    for s in a.seeds:
        for arm in a.arms:
            for var in a.variants:
                if (s, arm, var) in done:
                    continue
                with ctx.Pool(1) as pool:
                    r = pool.apply(_run, ((s, arm, var, a.node_limit),))
                with open(out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(s, arm, var, r["nodes"], f"{r['wall']:.0f}s", f"{r['prop_ms']:.2f}ms", f"agree={r['agree']}",
                      f"err={r['max_logit_err']}", f"state={r['peak_state_mb']:.0f}MB/{r['peak_states']}", flush=True)


if __name__ == "__main__":
    main()
