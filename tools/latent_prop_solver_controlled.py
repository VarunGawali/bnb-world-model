"""
CPU test 5b — controlled, profiled rerun of the equal-wall-time solver test.

Differences from the registered run (tools/latent_prop_solver.py, 4 workers):
  * one active benchmark process (runs strictly sequential, fresh process each);
  * PyTorch, OpenMP, MKL, OpenBLAS, NumExpr and HiGHS limited to one thread;
  * arm order randomised within each instance (seeded by the instance seed);
  * identical warm-up per run: a 10-node solve of dev instance 750050 with
    the same arm in the same process, discarded;
  * time limit 180 s with a 20,000-node cap so no run stops on nodes before 120 s;
  * per-component profiling (see `prof` and the *_time fields).
The registered results in solver_medium.jsonl are left untouched.

python tools/latent_prop_solver_controlled.py --seeds 750061 750062 750063 \
    --out results/latent_corr/solver_medium_controlled.jsonl
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "LPS_HIGHS_THREADS"):
    os.environ[_k] = "1"

import argparse, json, random, time
from multiprocessing import get_context
from pathlib import Path

ARMS = ["P0", "P2", "P3", "P4", "P5"]
WARM_SEED = 750050


def _run(job):
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    from tools.latent_prop_solver import _job, make_solver, CKPT
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    tier, seed, arm, nl, tl = job
    A, b, c = instance(tier, WARM_SEED, 0)
    make_solver(load_model(CKPT), arm, 10, 60).solve(A, b, c)        # warm-up, discarded
    la0 = os.getloadavg()[0]
    r = _job(job)
    r.update(load1_before=la0, load1_after=os.getloadavg()[0],
             torch_threads=torch.get_num_threads())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--node_limit", type=int, default=20000)
    ap.add_argument("--time_limit", type=float, default=180.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["seed"], json.loads(l)["arm"]) for l in open(out)} if out.exists() else set()
    jobs = []
    for s in a.seeds:
        order = list(a.arms); random.Random(s).shuffle(order)
        jobs += [(a.tier, s, arm, a.node_limit, a.time_limit, i) for i, arm in enumerate(order)]
    ctx = get_context("spawn")
    for (tier, s, arm, nl, tl, pos) in jobs:
        if (s, arm) in done:
            continue
        with ctx.Pool(1) as pool:
            r = pool.apply(_run, ((tier, s, arm, nl, tl),))
        r["order_pos"] = pos
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(s, arm, pos, r["nodes"], round(r["wall"]), round(r["cpu"]), round(r["bound"] or 0, 3),
              round(r["load1_before"], 2), flush=True)


if __name__ == "__main__":
    main()
