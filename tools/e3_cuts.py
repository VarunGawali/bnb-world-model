"""
E3 — root parity cuts inside A-3 + diving (docs/research/e3-bd-preregistration.md).

    PYTHONPATH=. BNB_BASIS_MODE=parent python tools/e3_cuts.py prep
    PYTHONPATH=. BNB_BASIS_MODE=parent python tools/e3_cuts.py run --out results/interventions/e3.jsonl

Timed runs: one fresh spawned process at a time, arm order shuffled per instance.
"""
from bnb_wm.threads import limit
limit()
import argparse, json, os, random, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

PREP = Path("checkpoints/e3")
ARMS = ("none", "full", "hind", "viol", "eff", "effpar", "rand")
NODES = {"medium": 2000, "hard": 1000}
DIVE = dict(root_dive="lp4", dive_every=200, dive_time_frac=0.10)
WARM_SEED = 750050
SEEDS = list(range(1600, 1605))


def prep_one(tier, seed):
    import highspy
    from tools.run_benchmark import instance
    from tools.zerohalf_rounds import LP
    from tools.parity_inference import separate
    A, b, c = instance(tier, seed, 0)
    lp = LP(A, b, c); L0, x = lp.solve()
    t0 = time.perf_counter()
    pool, bound = separate(np.asarray(A).astype(np.int64), x)
    gen_s = time.perf_counter() - t0
    W = np.array([p[0] for p in pool], np.int64); h = np.array([p[1] for p in pool], np.int64)
    viol = np.array([p[2] for p in pool])
    # hindsight: LP with the full pool, cut-row duals
    t1 = time.perf_counter()
    lp2 = LP(A, b, c); lp2.add([(W[i].astype(float), float(h[i])) for i in range(len(W))])
    Lf, _ = lp2.solve()
    duals = np.asarray(lp2.h.getSolution().row_dual)[A.shape[0]:]
    acq_s = time.perf_counter() - t1
    hind = np.flatnonzero(duals > 1e-9)
    K = max(len(hind), 1)
    norms = np.linalg.norm(W, axis=1)
    eff = viol / norms
    sets = {"none": np.array([], int), "full": np.arange(len(W)), "hind": hind,
            "viol": np.argsort(-viol, kind="stable")[:K], "eff": np.argsort(-eff, kind="stable")[:K]}
    chosen = []
    Wn = W / norms[:, None]
    for i in np.argsort(-eff, kind="stable"):
        if all(float(Wn[i] @ Wn[j]) < 0.8 for j in chosen):
            chosen.append(i)
        if len(chosen) >= K:
            break
    sets["effpar"] = np.array(chosen, int)
    sets["rand"] = np.random.default_rng(seed).choice(len(W), K, replace=False)
    PREP.mkdir(parents=True, exist_ok=True)
    np.savez(PREP / f"prep_{tier}_{seed}.npz", W=W, h=h, viol=viol, **{f"set_{k}": v for k, v in sets.items()})
    # root LP bound of each arm (no search)
    rootlb = {}
    for k, idx in sets.items():
        l3 = LP(A, b, c)
        if len(idx):
            l3.add([(W[i].astype(float), float(h[i])) for i in idx])
        rootlb[k] = l3.solve()[0]
    return dict(tier=tier, seed=seed, L0=L0, pool=len(W), K=K, gen_s=gen_s, acq_s=acq_s, L_full=Lf, bound=bound,
                rootlb=rootlb, nnz={k: float(np.mean([np.count_nonzero(W[i]) for i in v])) if len(v) else 0 for k, v in sets.items()})


def run_one(job):
    from bnb_wm.threads import torch_threads, runtime_info, check
    torch_threads(1)
    from tools.latent_prop_solver import _job, make_solver, CKPT
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    tier, seed, arm = job
    Aw, bw, cw = instance(tier, WARM_SEED, 0)
    make_solver(load_model(CKPT), "P2", 10, 60, anchor=3, **DIVE).solve(Aw, bw, cw)         # warm-up, discarded
    opts = dict(anchor=3, **DIVE)
    if arm != "none":
        opts["root_cuts"] = (str(PREP / f"prep_{tier}_{seed}.npz"), arm.replace("_hidden", ""))
        if arm.endswith("_hidden"):                 # E3.1: LP gets the cuts, encoder does not
            opts["hide_cuts"] = True
    la0 = os.getloadavg()[0]
    # amendment (2027-01-02): full-pool runs on hard capped at 1,200 s wall (one ran > 90 min)
    tl = 1200.0 if (tier == "hard" and arm == "full") else 1e9
    r = _job((tier, seed, "P2", NODES[tier], tl, opts))
    ti = runtime_info()
    r.update(e3_arm=arm, load1_before=la0, threads=ti, thread_violations=check(ti), basis_mode=os.environ.get("BNB_BASIS_MODE"))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "run"]); ap.add_argument("--out", default="results/interventions/e3.jsonl")
    ap.add_argument("--tiers", nargs="+", default=["medium", "hard"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    a = ap.parse_args()
    if a.cmd == "prep":
        out = Path("results/interventions/e3_prep.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for tier in ("medium", "hard"):
                for s in SEEDS:
                    r = prep_one(tier, s); f.write(json.dumps(r, default=float) + "\n")
                    print(tier, s, "pool", r["pool"], "K", r["K"], "rootlb", {k: round(v - r["L0"], 4) for k, v in r["rootlb"].items()}, flush=True)
        return
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["tier"], r["seed"], r["e3_arm"]) for r in map(json.loads, open(out))} if out.exists() else set()
    ctx = get_context("spawn")
    for tier in a.tiers:
        for s in SEEDS:
            order = list(a.arms); random.Random(s).shuffle(order)
            for arm in order:
                if (tier, s, arm) in done:
                    continue
                with ctx.Pool(1) as pool:
                    r = pool.apply(run_one, ((tier, s, arm),))
                with open(out, "a") as f:
                    f.write(json.dumps(r, default=float) + "\n")
                print(tier, s, arm, r["nodes"], round(r["wall"]), round(r["bound"] or 0, 4), r["obj"], f"load={r['load1_before']:.2f}", flush=True)


if __name__ == "__main__":
    main()
