"""
Stage 4A.1 saved-data checks (docs/research/stage4a1-reformulation.md §9; spec
committed before execution). No LP re-solves, training or solver runs.

    PYTHONPATH=. python tools/stage4a1_checks.py --workers 4

Check 1: decomposition of the initial child-dual slope along the Stage 4A
         local / exact directions into direct benefit and penalty groups.
Check 2: child duals recovered by matching recorded parent -> recorded child
         (bounds + {x_choice = d}, depth + 1, objective = v + kid_graw), and the
         structure of the price change Δy = y_child - y_parent.
"""
from bnb_wm.threads import limit
limit()
import argparse, json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from tools.stage4a_analyze import child_eval, LAM, Y_POS, Y_ZERO, R_ZERO

INST = list(range(1600, 1645))
XT = 1e-6
KS = (5, 10, 20, 50)
NRAND = 5


def load_inst(seed):
    from tools.run_benchmark import instance
    A, b, c = instance("medium", seed, 0)
    A = np.asarray(A, np.float64); b = np.asarray(b, np.float64); c = np.asarray(c, np.float64)
    d = dict(np.load(f"checkpoints/stage3/medium_{seed}.npz"))
    n = A.shape[1]
    bits = np.unpackbits(d["par_bits"], axis=1)[:, :2 * n].reshape(-1, 2, n).astype(bool)
    return A, b, c, d, bits


def parent_state(A, b, c, d, bits, t):
    y = d["par_y"][t].astype(np.float64); y[y <= Y_ZERO] = 0.0
    lb = bits[t, 0].astype(np.float64); ub = 1.0 - bits[t, 1].astype(np.float64)
    r = c - A.T @ y; r[np.abs(r) <= R_ZERO] = 0.0
    return y, lb, ub, r


# ------------------------------------------------------------------ check 1
def check1_job(args):
    seed, rows = args
    A, b, c, d, bits = load_inst(seed)
    out = []
    for t in rows:
        y, lb, ub, r = parent_state(A, b, c, d, bits, t)
        v = float(d["v"][t]); x = d["par_x"][t].astype(np.float64)
        s = A @ x - b
        free = lb < ub
        Z = free & (r == 0)
        zfrac = Z & (x > XT) & (x < 1 - XT); zlo = Z & (x <= XT); zhi = Z & (x >= 1 - XT)
        P = np.flatnonzero(y > Y_POS)
        F = np.flatnonzero(free & (x > XT) & (x < 1 - XT))
        M = A[np.ix_(P, F)]; K = M @ M.T + LAM * np.eye(len(P))
        rec = dict(seed=seed, t=int(t), nZfrac=int(zfrac.sum()), nZlo=int(zlo.sum()), nZhi=int(zhi.sum()), c=[])
        for q in range(3):
            j = int(d["top"][t, q])
            if j < 0:
                continue
            a = A[P, j]
            if a.sum() == 0:
                continue
            dirs = {"local": a / (a @ a)}
            u = np.linalg.solve(K, a); dirs["exact"] = u / (a @ u)
            for name, pP in dirs.items():
                for side, dd in ((0, 1.0), (1, 0.0)):
                    p = np.zeros_like(y); p[P] = (-pP if dd == 1.0 else pP)
                    h = -(p @ A)
                    msk = np.ones(len(x), bool); msk[j] = False
                    direct = (dd - x[j]) * h[j]
                    slack = float(s @ p)
                    w_frac = float(np.sum((x * np.maximum(h, 0) + (1 - x) * np.maximum(-h, 0))[zfrac & msk]))
                    w_lo = float(np.sum(np.maximum(-h, 0)[zlo & msk]))
                    w_hi = float(np.sum(np.maximum(h, 0)[zhi & msk]))
                    s0 = direct - slack - w_frac - w_lo - w_hi
                    ref = child_eval(A, b, c, y, r, lb, ub, v, p, j, dd)["s0"]
                    rec["c"].append(dict(dir=name, side=side, direct=direct, slack=slack, frac=w_frac, lo=w_lo, hi=w_hi,
                                         s0=s0, s0_ref=ref))
        out.append(rec)
    return out


# ------------------------------------------------------------------ check 2
def D_child(As, b, c, yv, lbc, ubc):
    rr = c - As.T @ yv
    return float(b @ yv + np.minimum(lbc * rr, ubc * rr).sum())


def check2_job(seed):
    A, b, c, d, bits = load_inst(seed)
    As = sp.csr_matrix(A)
    n = A.shape[1]; m = A.shape[0]
    keys = defaultdict(list)
    for t in range(len(d["v"])):
        keys[d["par_bits"][t].tobytes()].append(t)
    rng = np.random.default_rng(seed)
    res, nparent, cand_fail = [], len(d["v"]), defaultdict(int)
    for t in range(len(d["v"])):
        j = int(d["choice"][t])
        q = int(np.flatnonzero(d["top"][t] == j)[0])
        for side, dd in ((0, 1.0), (1, 0.0)):
            cb = bits[t].copy()
            if dd == 1.0:
                cb[0, j] = True
            else:
                cb[1, j] = True
            key = np.packbits(cb.reshape(-1)).tobytes()
            hits = [u for u in keys.get(key, []) if u > t and d["depth"][u] == d["depth"][t] + 1]
            if not hits:
                cand_fail["no_record"] += 1; continue
            u = hits[0]
            g = float(d["kid_graw"][t, q, side])
            if abs(float(d["v"][u]) - float(d["v"][t]) - g) > 1e-5:
                cand_fail["objective_mismatch"] += 1; continue
            yp, lb, ub, _ = parent_state(A, b, c, d, bits, t)
            yc = d["par_y"][u].astype(np.float64); yc[yc <= Y_ZERO] = 0.0
            lbc = bits[u, 0].astype(np.float64); ubc = 1.0 - bits[u, 1].astype(np.float64)
            vp = float(d["v"][t])
            dy = yc - yp
            ad = np.abs(dy)
            tot = ad.sum()
            R0 = A[:, j] > 0
            cols = np.flatnonzero(A[R0].any(0))
            R1 = (A[:, cols].any(1)) & ~R0
            R2 = ~(R0 | R1)
            Dfull = D_child(As, b, c, yc, lbc, ubc)

            def rec_of(S):
                y2 = yp.copy(); y2[S] = yc[S]
                return max(0.0, D_child(As, b, c, y2, lbc, ubc) - vp) / g if g > 1e-9 else np.nan

            def rnd(k):
                return float(np.mean([rec_of(rng.choice(m, k, replace=False)) for _ in range(NRAND)])) if k > 0 else 0.0
            order = np.argsort(-ad)
            row = dict(seed=seed, t=t, u=int(u), side=side, traj="a3" if seed % 2 == 0 else "sb3", g=g,
                       full_recovery=(Dfull - vp) / g if g > 1e-9 else np.nan,
                       frac_changed=float((ad > 1e-6).mean()), n_changed=int((ad > 1e-6).sum()),
                       top_share={k: float(ad[order[:k]].sum() / tot) if tot > 0 else np.nan for k in (5, 10, 20)},
                       loc_mass=[float(ad[R].sum() / tot) if tot > 0 else np.nan for R in (R0, R1, R2)],
                       loc_changed=[int(((ad > 1e-6) & R).sum()) for R in (R0, R1, R2)],
                       loc_rows=[int(R.sum()) for R in (R0, R1, R2)],
                       pos_to_zero=int(((yp > Y_POS) & (yc <= Y_ZERO)).sum()),
                       zero_to_pos=int(((yp <= Y_ZERO) & (yc > Y_POS)).sum()),
                       n_priced_parent=int((yp > Y_POS).sum()),
                       rec_top={k: rec_of(order[:k]) for k in KS}, rnd_top={k: rnd(k) for k in KS},
                       rec_R0=rec_of(np.flatnonzero(R0)), rnd_R0=rnd(int(R0.sum())),
                       rec_R01=rec_of(np.flatnonzero(R0 | R1)), rnd_R01=rnd(int((R0 | R1).sum())))
            res.append(row)
    return dict(seed=seed, n_parent=nparent, rows=res, fail=dict(cand_fail))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    raw = json.load(open("results/stage4/stage4a_raw.json"))
    par = defaultdict(list)
    for r in raw:
        par[r["seed"]].append(r["t"])
    jobs1 = []
    for s, ts in par.items():
        ts = sorted(ts)
        for k in range(0, len(ts), 250):
            jobs1.append((s, ts[k:k + 250]))
    Path("results/stage4").mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(a.workers) as pool:
        c1 = []
        for i, chunk in enumerate(pool.imap_unordered(check1_job, jobs1)):
            c1.extend(chunk); print(f"check1 {i + 1}/{len(jobs1)}", flush=True)
        print("check 1 done", len(c1), flush=True)
        c2 = []
        for i, x in enumerate(pool.imap_unordered(check2_job, INST)):
            c2.append(x); print(f"check2 {i + 1}/{len(INST)}", flush=True)
        print("check 2 done", flush=True)
    json.dump(dict(check1=c1, check2=c2), open("results/stage4/stage4a1_raw.json", "w"), default=float)


if __name__ == "__main__":
    main()
