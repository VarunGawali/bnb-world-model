"""Per-call GNN encoder timing for A-3 (diagnostic for the 8.8 -> 13.3 s encode-time rise).

Runs A-3 on one medium instance for the full time limit, once per basis mode,
each in a fresh 1-thread process, and records every shallow (GNN) encode call:
start time in the run, duration, process RSS and node count at the call.

    PYTHONPATH=. python tools/encoder_timing_check.py --seed 750084 \
        --out results/latent_corr/encoder_timing_check.jsonl
"""
from bnb_wm.threads import limit
limit()

import argparse, json, os, resource, time
from multiprocessing import get_context


def _run(args):
    seed, mode, tl = args
    os.environ["BNB_BASIS_MODE"] = mode
    import torch
    from bnb_wm.threads import torch_threads, runtime_info, check
    torch_threads(1)
    from tools.run_benchmark import instance
    from tools.latent_prop_solver import make_solver, CKPT
    from tools.real_child_check import load_model
    A, b, c = instance("medium", seed, 0)
    Aw, bw, cw = instance("medium", 750050, 0)
    model = load_model(CKPT)
    make_solver(model, "P2", 10, 60, anchor=3).solve(Aw, bw, cw)     # warm-up, discarded
    s = make_solver(model, "P2", 10 ** 6, tl, anchor=3)
    calls = []
    orig = s._encode
    t0 = [None]

    def timed(sol, vlb, vub):
        n0 = s._nenc
        t = time.perf_counter()
        out = orig(sol, vlb, vub)
        if s._nenc > n0:                                            # a real GNN encode
            calls.append(dict(t=t - t0[0], dur=time.perf_counter() - t,
                              rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        return out
    s._encode = timed
    t0[0] = time.perf_counter()
    r = s.solve(A, b, c)
    ti = runtime_info()
    return dict(seed=seed, basis_mode=mode, nodes=int(r.n_nodes), calls=calls,
                enc_shallow=s._prof["enc_shallow"], encode_time=float(s._timing.get("encode", 0.0)),
                load1=os.getloadavg()[0], threads=ti, thread_violations=check(ti))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=750084)
    ap.add_argument("--time_limit", type=float, default=300.0)
    ap.add_argument("--modes", nargs="+", default=["legacy", "parent"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ctx = get_context("spawn")
    for m in a.modes:
        with ctx.Pool(1) as p:
            r = p.apply(_run, ((a.seed, m, a.time_limit),))
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        d = [x["dur"] * 1e3 for x in r["calls"]]
        print(m, r["nodes"], "calls", len(d), "first %.0f ms" % d[0], "rest median %.0f ms" % sorted(d[1:])[len(d[1:]) // 2],
              "sum %.2f s" % (sum(d) / 1e3), "viol", r["thread_violations"], flush=True)


if __name__ == "__main__":
    main()
