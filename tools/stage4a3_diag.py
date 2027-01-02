"""
Stage 4A.3 D1-D5 (docs/research/stage4a3-economic-events.md §7; amended spec
committed before execution). Saved data only; no training, no LP solves.

    PYTHONPATH=. python tools/stage4a3_diag.py --workers 4
"""
from bnb_wm.threads import limit
limit()
import argparse, json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import tools.stage4a2_checks as S

SHARES = (0.5, 0.8, 0.9, 0.95)
KS = (16, 32, 64)
SEL = list(range(1640, 1645))
FLOOR = 1e-6


def kshare(v, p):
    v = np.sort(v[v > 1e-12])[::-1]
    if v.sum() <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(v) / v.sum(), p - 1e-12) + 1)


def recall(contrib, score, K, rng=None):
    tot = contrib.sum()
    if tot <= 0:
        return np.nan
    if score is None:                                          # random
        return float(np.mean([contrib[rng.choice(len(contrib), min(K, len(contrib)), replace=False)].sum() / tot for _ in range(5)]))
    idx = np.argsort(-score, kind="stable")[:K]
    return float(contrib[idx].sum() / tot)


def d13_job(args):
    seed, picks = args
    A, b, c, d, bits = S.load(seed)
    m, n = A.shape
    pairs = S.match(d, bits)
    rng = np.random.default_rng(seed + 99)
    out = []
    for (t, u, side, j) in [pairs[i] for i in picks]:
        Pp, Cc = S.state(A, b, c, d, bits, t), S.state(A, b, c, d, bits, u)
        y, lb, ub = Pp["y"], Pp["lb"], Pp["ub"]
        r = c - A.T @ y; r[np.abs(r) <= S.R_ZERO] = 0.0
        xc = Cc["x"]
        sc = A @ xc - b
        e = y * np.maximum(sc, 0.0)
        f = np.maximum(r, 0) * (xc - lb) + np.maximum(-r, 0) * (ub - xc)
        f = np.maximum(f, 0.0)
        g = float(Cc["v"] - Pp["v"])
        inc = A[:, j] > 0
        fam = {"incident": e[inc], "nonincident": e[~inc], "columns": f, "all": np.concatenate([e, f])}
        rec = dict(seed=seed, side=side, traj="a3" if seed % 2 == 0 else "sb3", g=g, sum_err=float(e.sum() + f.sum() - g),
                   share={k: float(v.sum() / g) if g > 0 else np.nan for k, v in fam.items()},
                   k={k: {str(p): kshare(v, p) for p in SHARES} for k, v in fam.items()})
        # D3 scores
        rows_j = np.flatnonzero(inc)
        cols_near = A[rows_j].any(0)                                # columns covering a row of j
        rowcols = A.sum(1)
        prox_row = np.where(inc, np.inf, (A[:, cols_near].sum(1)) / np.maximum(rowcols, 1))
        prox_row_f = np.where(inc, 10.0, 0.0) + np.where(inc, 0.0, prox_row)
        shared_col = A[rows_j].sum(0).astype(float)
        cand_rows = np.flatnonzero(y > 0)                           # only priced rows can contribute
        cand_cols = np.flatnonzero((r != 0) & (lb < ub))            # only nonzero-rc free columns
        er, fc = e[cand_rows], f[cand_cols]
        row_scores = {"weight": y[cand_rows], "proximity": np.where(inc[cand_rows], 1e9, prox_row[cand_rows]),
                      "proposed": y[cand_rows] * prox_row_f[cand_rows], "hindsight": er}
        col_scores = {"weight": 1.0 / (np.abs(r[cand_cols]) + 1e-3), "proximity": shared_col[cand_cols],
                      "proposed": shared_col[cand_cols] / (np.abs(r[cand_cols]) + 1e-3), "hindsight": fc}
        inc_c = inc[cand_rows]
        rr = {}
        for K in KS:
            for name in ("random", "weight", "proximity", "proposed", "hindsight"):
                sr = None if name == "random" else row_scores[name]
                scl = None if name == "random" else col_scores[name]
                # families
                rr[f"incident_{name}_{K}"] = recall(er[inc_c], None if sr is None else sr[inc_c], K, rng)
                rr[f"nonincident_{name}_{K}"] = recall(er[~inc_c], None if sr is None else sr[~inc_c], K, rng)
                rr[f"columns_{name}_{K}"] = recall(fc, scl, K, rng)
                # combined: K/2 rows + K/2 columns (hindsight: top-K overall)
                if name == "hindsight":
                    allv = np.concatenate([er, fc]); rr[f"all_{name}_{K}"] = recall(allv, allv, K)
                else:
                    tot = er.sum() + fc.sum()
                    if name == "random":
                        vals = []
                        for _ in range(5):
                            ir = rng.choice(len(er), min(K // 2, len(er)), replace=False)
                            ic = rng.choice(len(fc), min(K // 2, len(fc)), replace=False)
                            vals.append((er[ir].sum() + fc[ic].sum()) / tot)
                        rr[f"all_{name}_{K}"] = float(np.mean(vals)) if tot > 0 else np.nan
                    else:
                        ir = np.argsort(-sr, kind="stable")[:K // 2]; ic = np.argsort(-scl, kind="stable")[:K // 2]
                        rr[f"all_{name}_{K}"] = float((er[ir].sum() + fc[ic].sum()) / tot) if tot > 0 else np.nan
        rec["recall"] = rr
        out.append(rec)
    return out


def sample():
    with get_context("spawn").Pool(4) as pool:
        counts = pool.map(S._count, S.INST)
    strata = defaultdict(list)
    for seed, pairs in zip(S.INST, counts):
        for i, side in enumerate(pairs):
            strata[(side, seed % 2)].append((seed, i))
    rng = np.random.default_rng(20270101)                           # same sample as Stage 4A.2
    picks = defaultdict(list)
    for key, lst in strata.items():
        for k in rng.choice(len(lst), min(S.N_PER, len(lst)), replace=False):
            s, i = lst[k]; picks[s].append(i)
    return [(s, sorted(v)) for s, v in picks.items()]


# ------------------------------------------------------------------ D2 / D4 (stored six-child data)
def d24(arm="Grel"):
    import torch
    import tools.stage3_train as T
    D = T.load()
    raw = dict(np.load(T.DATA))
    seed = D["seed"]
    rows = np.flatnonzero(np.isin(seed, SEL))
    v = D["valid"].numpy()[rows]
    g = raw["g"].astype(np.float64)[rows]                           # (N,3,2) raw gains (no capping binds)
    comp = raw["comp"].astype(np.float64)[rows]                     # (N,3,2,3): own, other, R+ + R-
    inst = seed[rows]
    L = lambda G: np.where(v, np.log(np.maximum(G[..., 0], FLOOR)) + np.log(np.maximum(G[..., 1], FLOOR)), -np.inf)
    Lt = L(g)
    n = np.arange(len(rows))
    win = np.argmax(Lt, 1)
    a3 = Lt[n, win] - Lt[:, 0]

    def rec_of(G):
        Lh = L(G)
        ch = np.argmax(Lh == Lh.max(1, keepdims=True), 1)
        reg = Lt[n, win] - Lt[n, ch]
        return {s: float(1 - reg[inst == s].mean() / a3[inst == s].mean()) for s in SEL}

    preds = []
    for sd in range(3):
        mdl = T.make(arm); mdl.load_state_dict(torch.load(T.MODELS / f"{arm}_s{sd}.pt")); mdl.eval()
        o = T.predict(mdl, D, torch.as_tensor(rows))
        preds.append((o["comp"].numpy().astype(np.float64), o["gain"].numpy().astype(np.float64)))
    out = {}
    # D2 oracles
    repl = {"G-rel": [], "O1": [0], "O2": [1], "O3": [2], "O4": [1, 2], "O5": [0, 1, 2]}
    for name, ks in repl.items():
        per = []
        for cp, gp in preds:
            c2 = cp.copy()
            for k in ks:
                c2[..., k] = comp[..., k]
            per.append(rec_of(c2.sum(-1)))
        out[f"D2_{name}"] = {s: float(np.mean([p[s] for p in per])) for s in SEL}
    # D4a interpolation
    for a in (0, 0.25, 0.5, 0.75, 1.0):
        out[f"D4a_{a}"] = {s: float(np.mean([rec_of((1 - a) * gp + a * g)[s] for _, gp in preds])) for s in SEL}
    # D4b synthetic
    rng = np.random.default_rng(4)
    for kind in ("node", "side", "cand", "indep"):
        for sg in (0.05, 0.1, 0.2, 0.3):
            per = []
            for _ in range(5):
                N = len(rows)
                if kind == "node":
                    eps = rng.normal(0, sg, (N, 1, 1))
                elif kind == "side":
                    eps = rng.normal(0, sg, (N, 1, 2))
                elif kind == "cand":
                    eps = rng.normal(0, sg, (N, 3, 1))
                else:
                    eps = rng.normal(0, sg, (N, 3, 2))
                per.append(rec_of(g * np.exp(eps)))
            out[f"D4b_{kind}_{sg}"] = {s: float(np.mean([p[s] for p in per])) for s in SEL}
    # D4c G-rel error structure (log errors on valid, full nodes)
    full = v.all(1)
    parts = []
    for _, gp in preds:
        e = np.log(np.maximum(gp, FLOOR)) - np.log(np.maximum(g, FLOOR))
        e = e[full]
        node = e.mean((1, 2), keepdims=True)
        cand = (e - node).mean(2, keepdims=True)
        side = (e - node).mean(1, keepdims=True)
        resid = e - node - cand - side
        parts.append([float(node.var()), float(cand.var()), float(side.var()), float(resid.var()), float(e.var())])
    out["D4c_var_node_cand_side_resid_total"] = np.mean(parts, 0).tolist()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    tasks = sample()
    res = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(d13_job, tasks)):
            res.extend(r); print(f"D1/D3 {i + 1}/{len(tasks)}", flush=True)
    d24r = d24()
    Path("results/stage4").mkdir(parents=True, exist_ok=True)
    json.dump(dict(d13=res, d24=d24r), open("results/stage4/stage4a3_raw.json", "w"), default=float)
    print("done")


if __name__ == "__main__":
    main()
