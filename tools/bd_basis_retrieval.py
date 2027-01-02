"""
B + D — choosing among existing valid bases at deep nodes (docs/research/e3-bd-preregistration.md).

    PYTHONPATH=. BNB_BASIS_MODE=parent python tools/bd_basis_retrieval.py --out results/interventions/bd_basis.jsonl

Phase 1: record an A-3 trajectory (no diving, parent warm starts): every node LP's
bounds, warm basis and returned basis. Phase 2: for sampled deep nodes, re-solve the
identical LP on an isolated, cleared HiGHS instance from each candidate basis available
before the decision; 3 selection + 3 independent evaluation repetitions (interleaved,
random order). Run alone (timing).
"""
from bnb_wm.threads import limit
limit()
import argparse, json, time
from pathlib import Path

import numpy as np

NODES = {"medium": 600, "hard": 300}
SAMPLE = 150
REPS = 3
NEAR_K = 50


def record(tier, seed):
    import torch
    from bnb_wm.threads import torch_threads
    torch_threads(1)
    from tools.latent_prop_solver import make_solver, CKPT
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    A, b, c = instance(tier, seed, 0)
    base = make_solver(load_model(CKPT), "P2", NODES[tier], 1e9, anchor=3)
    Cls = type(base)
    recs = []

    class Rec(Cls):
        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            key = None if warm_basis is None else (np.asarray(warm_basis[0], np.int8).tobytes() + np.asarray(warm_basis[1], np.int8).tobytes())
            out = None
            if r.feasible and r.basis is not None:
                out = (np.asarray(r.basis[0], np.int8), np.asarray(r.basis[1], np.int8))
            recs.append(dict(lb=np.asarray(vlb) > 0.5, ub=np.asarray(vub) < 0.5, warm_key=key,
                             warm=None if warm_basis is None else (np.asarray(warm_basis[0], np.int8), np.asarray(warm_basis[1], np.int8)),
                             out=out))
            return r

    s = Rec(load_model(CKPT), torch.device("cpu"), base.cfg)
    s.solve(A, b, c)
    # parent links by basis identity (content hash)
    outkey = {}
    for t, r in enumerate(recs):
        r["parent"] = outkey.get(r["warm_key"]) if r["warm_key"] is not None else None
        if r["out"] is not None:
            outkey.setdefault(r["out"][0].tobytes() + r["out"][1].tobytes(), t)
    for t, r in enumerate(recs):
        d, p = 0, r["parent"]
        while p is not None and d < 200:
            d += 1; p = recs[p]["parent"]
        r["depth"] = d
    return A, b, c, recs


def timing(A, c, recs, rng):
    import highspy as hs
    from tools.intervention_screen import build
    h = build(A, c)
    S = hs.HighsBasisStatus
    n = A.shape[1]
    deep = [t for t, r in enumerate(recs) if r["depth"] > 3 and r["parent"] is not None and r["out"] is not None]
    pick = deep if len(deep) <= SAMPLE else [deep[i] for i in np.linspace(0, len(deep) - 1, SAMPLE).astype(int)]
    rows = []
    for t in pick:
        r = recs[t]; p = r["parent"]
        cands = {"parent": r["warm"]}
        gp = recs[p]["warm"] if recs[p]["warm"] is not None else None
        if gp is not None:
            cands["grandparent"] = gp
        if t > 0 and recs[t - 1]["out"] is not None and t - 1 != p:
            cands["recent"] = recs[t - 1]["out"]
        sib = [u for u in range(t) if recs[u]["parent"] == p and recs[u]["out"] is not None and u != t]
        if sib:
            cands["sibling"] = recs[sib[-1]]["out"]
        t0 = time.perf_counter()
        lo = max(0, t - NEAR_K)
        best, bd = None, None
        key = np.concatenate([r["lb"], r["ub"]])
        for u in range(lo, t):
            if u == p or recs[u]["out"] is None:
                continue
            dist = int(np.count_nonzero(np.concatenate([recs[u]["lb"], recs[u]["ub"]]) != key))
            if bd is None or dist < bd:
                best, bd = u, dist
        retrieval_ms = 1e3 * (time.perf_counter() - t0)
        if best is not None:
            cands["nearest"] = recs[best]["out"]
        lbv = r["lb"].astype(float); ubv = np.where(r["ub"], 0.0, 1.0)
        h.changeColsBounds(n, np.arange(n, dtype=np.int32), lbv, ubv)
        meas = {k: {"sel": [], "eval": [], "iters": []} for k in cands}
        order = [(k, ph) for k in cands for ph in ("sel", "eval") for _ in range(REPS)]
        rng.shuffle(order)
        obj = {}
        for k, ph in order:
            h.clearSolver()
            B = hs.HighsBasis(); B.col_status = [S(int(v)) for v in cands[k][0]]; B.row_status = [S(int(v)) for v in cands[k][1]]; B.valid = True
            t1 = time.perf_counter()
            ok = h.setBasis(B) == hs.HighsStatus.kOk
            h.run()
            ms = 1e3 * (time.perf_counter() - t1)
            meas[k][ph].append(ms); meas[k]["iters"].append(int(h.getInfo().simplex_iteration_count)); meas[k]["ok"] = ok
            obj[k] = h.getObjectiveValue()
        vals = list(obj.values())
        assert max(vals) - min(vals) < 1e-6 * (1 + abs(vals[0])), obj
        rows.append(dict(t=t, depth=r["depth"], retrieval_ms=retrieval_ms,
                         cands={k: dict(sel=float(np.median(v["sel"])), eval=float(np.median(v["eval"])), iters=float(np.median(v["iters"])), ok=v.get("ok"))
                                for k, v in meas.items()}))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["tier"], r["seed"]) for r in map(json.loads, open(out))} if out.exists() else set()
    for tier in ("medium", "hard"):
        for seed in (1600, 1601):
            if (tier, seed) in done:
                continue
            A, b, c, recs = record(tier, seed)
            rows = timing(A, c, recs, np.random.default_rng(seed))
            with open(out, "a") as f:
                f.write(json.dumps(dict(tier=tier, seed=seed, n_recorded=len(recs), rows=rows), default=float) + "\n")
            print(tier, seed, "recorded", len(recs), "timed", len(rows), flush=True)


if __name__ == "__main__":
    main()
