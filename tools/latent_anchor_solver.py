"""
CPU test 6, Stage 2 — solver-level anchor-depth ablation (controlled timing).
Pre-registration: results/latent_corr/anchor_solver_preregistration.md.

Per instance, 17 runs: for anchor depth d in {0, 3, 6}
  hyb   v3 on fresh encodings at depth <= d, PC-0 below   (hyb-6 = current deployment, common reference)
  A     fixed-anchor direct scorer
  B     recursive copy + G            (incremental, fp32 cache)
  C     pretrained dynamics + G       (incremental, fp32 cache)
  D     new transition + G            (incremental, fp32 cache)
  R     random-init dynamics + G      (incremental, fp32 cache; d in {0, 3} only)
Controlled: one process at a time (fresh process per run), every numerical
library and HiGHS at 1 thread, arm order shuffled per instance, identical
warm-up, 180 s, 20,000-node cap. Thread state is recorded with every run.

python tools/latent_anchor_solver.py --seeds 750071 750072 750073 --out results/latent_corr/anchor_solver_pilot.jsonl
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("BNB_THREADS", "1")

import argparse, json, random
from multiprocessing import get_context
from pathlib import Path

CODE = {"hyb": "P0", "A": "P2", "B": "P3", "C": "P4", "D": "P5", "R": "P6"}
WARM_SEED = 750050


def configs():
    out = []
    for d in (0, 3, 6):
        for k in ("hyb", "A", "B", "C", "D", "R"):
            if k == "R" and d == 6:
                continue
            out.append((k, d))
    return out


def _run(job):
    import torch
    from bnb_wm.threads import torch_threads, runtime_info, check
    torch_threads(1)
    from tools.latent_prop_solver import _job, make_solver, CKPT
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    tier, seed, kind, d, nl, tl = job
    opts = {"anchor": d}
    if kind in ("B", "C", "D", "R"):
        opts["inc"] = "fp32"
    A, b, c = instance(tier, WARM_SEED, 0)
    make_solver(load_model(CKPT), CODE[kind], 10, 60, **opts).solve(A, b, c)      # warm-up, discarded
    la0 = os.getloadavg()[0]
    r = _job((tier, seed, CODE[kind], nl, tl, opts))
    ti = runtime_info()
    r.update(kind=kind, anchor=d, load1_before=la0, load1_after=os.getloadavg()[0],
             threads=ti, thread_violations=check(ti))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=20000)
    ap.add_argument("--time_limit", type=float, default=180.0)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to 'kind:d' configs, e.g. A:0 hyb:6")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["kind"], r["anchor"]) for r in map(json.loads, open(out))} if out.exists() else set()
    cfgs = configs()
    if a.only:
        cfgs = [(k, d) for k, d in cfgs if f"{k}:{d}" in a.only]
    ctx = get_context("spawn")
    for s in a.seeds:
        order = list(cfgs); random.Random(s).shuffle(order)
        for pos, (k, d) in enumerate(order):
            if (s, k, d) in done:
                continue
            with ctx.Pool(1) as pool:
                r = pool.apply(_run, ((a.tier, s, k, d, a.node_limit, a.time_limit),))
            r["order_pos"] = pos
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(s, f"{k}-{d}", pos, r["nodes"], round(r["wall"]), round(r["bound"] or 0, 3),
                  f"enc={r['encoder_calls']}", f"state={r['peak_state_mb']:.0f}MB", f"load={r['load1_before']:.2f}",
                  f"viol={r['thread_violations']}", flush=True)


if __name__ == "__main__":
    main()
