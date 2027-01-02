"""
Stage 4A.2 Q1-Q3 (docs/research/stage4a2-active-system.md §7; spec committed
before execution). Matched recorded parent -> child pairs only; no new LP
solves, training or solver runs.

    PYTHONPATH=. python tools/stage4a2_checks.py --workers 4
"""
from bnb_wm.threads import limit
limit()
import argparse, json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp

Y_POS, Y_ZERO, R_ZERO, T_TOL, XT = 1e-6, 1e-9, 1e-6, 1e-6, 1e-6
RANK_TOL, COND_MAX = 1e-10, 1e12
KS = (1, 2, 5, 10)
NDRAW = 5
INST = list(range(1600, 1645))
N_PER = 1000


def load(seed):
    from tools.run_benchmark import instance
    A, b, c = instance("medium", seed, 0)
    A = np.asarray(A, np.float64); b = np.asarray(b, np.float64); c = np.asarray(c, np.float64)
    d = dict(np.load(f"checkpoints/stage3/medium_{seed}.npz"))
    n = A.shape[1]
    bits = np.unpackbits(d["par_bits"], axis=1)[:, :2 * n].reshape(-1, 2, n).astype(bool)
    return A, b, c, d, bits


def match(d, bits):
    keys = defaultdict(list)
    for t in range(len(d["v"])):
        keys[d["par_bits"][t].tobytes()].append(t)
    out = []
    for t in range(len(d["v"])):
        j = int(d["choice"][t]); q = int(np.flatnonzero(d["top"][t] == j)[0])
        for side, dd in ((0, 1.0), (1, 0.0)):
            cb = bits[t].copy()
            cb[0 if dd == 1.0 else 1, j] = True
            hits = [u for u in keys.get(np.packbits(cb.reshape(-1)).tobytes(), []) if u > t and d["depth"][u] == d["depth"][t] + 1]
            if hits and abs(float(d["v"][hits[0]]) - float(d["v"][t]) - float(d["kid_graw"][t, q, side])) <= 1e-5:
                out.append((t, hits[0], side, j))
    return out


def state(A, b, c, d, bits, t):
    y = d["par_y"][t].astype(np.float64); y[y <= Y_ZERO] = 0.0
    x = d["par_x"][t].astype(np.float64)
    lb = bits[t, 0].astype(np.float64); ub = 1.0 - bits[t, 1].astype(np.float64)
    s = A @ x - b
    T = np.flatnonzero(np.abs(s) <= T_TOL)
    P = np.flatnonzero(y > Y_POS)
    F = np.flatnonzero((lb < ub) & (x > XT) & (x < 1 - XT))
    return dict(y=y, x=x, lb=lb, ub=ub, T=T, P=P, F=F, v=float(d["v"][t]))


def geom(A, R, C):
    M = A[np.ix_(R, C)]
    if M.size == 0:
        return dict(rows=len(R), cols=len(C), rank=0, cond=np.inf)
    sv = np.linalg.svd(M, compute_uv=False)
    rk = int((sv > RANK_TOL * sv[0]).sum())
    return dict(rows=len(R), cols=len(C), rank=rk, cond=float(sv[0] / sv[-1]) if sv[-1] > 0 and len(sv) == min(M.shape) else np.inf)


def D_child(As, b, c, y, lb, ub):
    r = c - As.T @ y
    return float(b @ y + np.minimum(lb * r, ub * r).sum())


def reconstruct(A, As, b, c, Pr, Fr, lbc, ubc, vp, g, m):
    """Solve A[P', F']ᵀ y_P' = c_F', repair y >= 0, evaluate full box dual."""
    Pr = np.asarray(sorted(set(int(i) for i in Pr)), int); Fr = np.asarray(sorted(set(int(i) for i in Fr)), int)
    out = dict(ok=False, neg=False, singular=False, resid=np.nan, R=0.0)
    if len(Pr) == 0 or len(Fr) == 0:
        out["singular"] = True; return out
    Mt = A[np.ix_(Pr, Fr)].T                                   # (|F'|, |P'|)
    try:
        sv = np.linalg.svd(Mt, compute_uv=False)
        rk = int((sv > RANK_TOL * sv[0]).sum())
        full = rk == min(Mt.shape) and (sv[0] / sv[rk - 1] if rk else np.inf) <= COND_MAX
        if not full or Mt.shape[0] < Mt.shape[1]:              # rank-deficient, or more unknowns than equations
            out["singular"] = True; return out
        yP = np.linalg.solve(Mt, c[Fr]) if Mt.shape[0] == Mt.shape[1] else np.linalg.lstsq(Mt, c[Fr], rcond=None)[0]
    except np.linalg.LinAlgError:
        out["singular"] = True; return out
    if not np.all(np.isfinite(yP)):
        out["singular"] = True; return out
    y = np.zeros(m); y[Pr] = yP
    out["neg"] = bool((yP < -1e-9).any())
    y = np.maximum(y, 0.0)
    r = c - As.T @ y
    out["resid"] = float(np.abs(r[Fr]).max())
    out["R"] = max(0.0, D_child(As, b, c, y, lbc, ubc) - vp) / g if g > 1e-9 else np.nan
    out["ok"] = True
    return out


def job(args):
    seed, picks = args
    A, b, c, d, bits = load(seed)
    As = sp.csr_matrix(A); m, n = A.shape
    rng = np.random.default_rng(seed * 7 + 1)
    res = []
    allpairs = match(d, bits)
    by_parent = defaultdict(set)
    for t, u, side, j in allpairs:
        by_parent[t].add(side)
    for (t, u, side, j) in [allpairs[i] for i in picks]:
        Pp, Cc = state(A, b, c, d, bits, t), state(A, b, c, d, bits, u)
        g = float(Cc["v"] - Pp["v"])
        rec = dict(seed=seed, t=int(t), u=int(u), side=side, traj="a3" if seed % 2 == 0 else "sb3", g=g,
                   both_matched=len(by_parent[t]) == 2)
        # Q1
        rec["q1"] = {w: dict(T=len(S["T"]), P=len(S["P"]), F=len(S["F"]), TF=geom(A, S["T"], S["F"]), PF=geom(A, S["P"], S["F"]))
                     for w, S in (("parent", Pp), ("child", Cc))}
        # Q2
        Fs = np.intersect1d(Pp["F"], Cc["F"]); U = np.union1d(Pp["P"], Cc["P"])
        dy = Cc["y"] - Pp["y"]
        dr = -(As.T @ dy)
        leaving = np.setdiff1d(Pp["F"], Cc["F"])
        rk = geom(A, U, Fs)["rank"] if len(Fs) and len(U) else 0
        tot_Fp = np.abs(dr[Pp["F"]]).sum()
        rec["q2"] = dict(F_ret=len(Fs), F_enter=len(np.setdiff1d(Cc["F"], Pp["F"])), F_leave=len(leaving),
                         P_ret=len(np.intersect1d(Pp["P"], Cc["P"])), P_enter=len(np.setdiff1d(Cc["P"], Pp["P"])),
                         P_leave=len(np.setdiff1d(Pp["P"], Cc["P"])),
                         balance_resid=float(np.abs(A[:, Fs].T @ dy).max()) if len(Fs) else 0.0,
                         U=len(U), null_dim=len(U) - rk,
                         share_leave=float(np.abs(dr[leaving]).sum() / tot_Fp) if tot_Fp > 0 else np.nan,
                         share_Fs=float(np.abs(dr[Fs]).sum() / tot_Fp) if tot_Fp > 0 else np.nan,
                         share_inFp_of_all=float(tot_Fp / np.abs(dr).sum()) if np.abs(dr).sum() > 0 else np.nan,
                         nnz_drFp=int((np.abs(dr[Pp["F"]]) > 1e-6).sum()))
        # Q3
        lbc, ubc = Cc["lb"], Cc["ub"]
        Pc, Fc = list(Cc["P"]), list(Cc["F"])
        free_cols = np.flatnonzero(lbc < ubc)
        rowpool = np.setdiff1d(np.union1d(Pp["P"], Cc["T"]), Cc["P"])
        colpool = np.setdiff1d(Pp["F"], Cc["F"])
        other_rows = np.setdiff1d(np.arange(m), Cc["P"]); other_cols = np.setdiff1d(free_cols, Cc["F"])

        def swap(base, k, pool, other):
            base = list(base)
            if k > len(base):
                return None
            out_idx = rng.choice(len(base), k, replace=False)
            keep = [base[i] for i in range(len(base)) if i not in set(out_idx)]
            cand = pool if len(pool) >= k else other
            if len(cand) < k:
                return None
            return keep + list(rng.choice(cand, k, replace=False))

        q3 = {"k0": reconstruct(A, As, b, c, Pc, Fc, lbc, ubc, Pp["v"], g, m)}
        for k in KS:
            for kind in ("row", "col", "comb", "missed"):
                draws = []
                for _ in range(NDRAW):
                    Pr, Fr = list(Pc), list(Fc)
                    if kind == "row":
                        Pr = swap(Pc, k, rowpool, other_rows)
                    elif kind == "col":
                        Fr = swap(Fc, k, colpool, other_cols)
                    elif kind == "comb":
                        kr = int(rng.binomial(k, 0.5)); kc = k - kr
                        Pr = swap(Pc, kr, rowpool, other_rows) if kr else Pr
                        Fr = swap(Fc, kc, colpool, other_cols) if kc else Fr
                    else:                                                  # revert k true changes to parent status
                        ch = [("P", i) for i in np.setxor1d(Pp["P"], Cc["P"])] + [("F", i) for i in np.setxor1d(Pp["F"], Cc["F"])]
                        if len(ch) < k:
                            draws.append(None); continue
                        Ps, Fs_ = set(Pc), set(Fc)
                        for w, i in [ch[z] for z in rng.choice(len(ch), k, replace=False)]:
                            S_ = Ps if w == "P" else Fs_
                            par = Pp["P"] if w == "P" else Pp["F"]
                            if i in S_ and i not in par:
                                S_.discard(i)
                            elif i not in S_ and i in par:
                                S_.add(i)
                        Pr, Fr = list(Ps), list(Fs_)
                    draws.append(None if (Pr is None or Fr is None) else reconstruct(A, As, b, c, Pr, Fr, lbc, ubc, Pp["v"], g, m))
                q3[f"{kind}{k}"] = draws
        q3["all_missed"] = reconstruct(A, As, b, c, Pp["P"], Pp["F"], lbc, ubc, Pp["v"], g, m)
        rec["q3"] = q3
        res.append(rec)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    # matched pairs per instance (cheap), then a fixed stratified sample of 1,000 per side x trajectory
    with get_context("spawn").Pool(a.workers) as pool:
        counts = pool.map(_count, INST)
    strata = defaultdict(list)
    for seed, pairs in zip(INST, counts):
        for i, side in enumerate(pairs):
            strata[(side, seed % 2)].append((seed, i))
    rng = np.random.default_rng(20270101)
    picks = defaultdict(list)
    for key, lst in strata.items():
        for k in rng.choice(len(lst), min(N_PER, len(lst)), replace=False):
            s, i = lst[k]; picks[s].append(i)
    tasks = [(s, sorted(v)) for s, v in picks.items()]
    res = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks)):
            res.extend(r); print(f"{i + 1}/{len(tasks)}", flush=True)
    Path("results/stage4").mkdir(parents=True, exist_ok=True)
    json.dump(dict(strata={f"{k[0]}_{k[1]}": len(v) for k, v in strata.items()}, rows=res),
              open("results/stage4/stage4a2_raw.json", "w"), default=float)


def _count(seed):
    A, b, c, d, bits = load(seed)
    return [side for (t, u, side, j) in match(d, bits)]


if __name__ == "__main__":
    main()
