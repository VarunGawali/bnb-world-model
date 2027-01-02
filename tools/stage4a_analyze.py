"""
Stage 4A saved-data analysis (docs/research/stage4a-plan.md §2-§3; refinements
committed before execution). No fitting, no solver runs; 1645-1649 untouched.

    PYTHONPATH=. python tools/stage4a_analyze.py --workers 4

For each parent, each of A-3's top-3 candidates and each side (down: j -> 0,
up: j -> 1), evaluate the exact best child dual bound along a price ray
y + α p, α in [0, α_max] (concave piecewise-linear; exact kink walk):
  local     p ∝ a_j on positively priced rows P (aᵀp = 1)
  exact     p = K⁻¹a / (aᵀK⁻¹a), K = M Mᵀ + λI, M = A[P, F], λ = 0.1
  cg2       the same with 2 CG iterations from zero on K u = a
  hist      segments toward each of the previous 64 recorded duals (full vectors), best of 64
Down uses +p, up -p (h_j = -1 / +1). Lift L = max(0, max_α D_child - v).
"""
import argparse, json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

LAM, Y_POS, Y_ZERO, R_ZERO = 0.1, 1e-6, 1e-9, 1e-6
R_BORDER = (1e-7, 1e-5)
LIFT_ABS, REC_MULT, REC_FRAC = 1e-4, 10.0, 0.5
FLOOR = 1e-6
TRAIN, SELECT = list(range(1600, 1640)), list(range(1640, 1645))
DIRS = ("local", "exact", "cg2", "hist")
N_SAMPLE = 1000        # training parents per trajectory type
HIST = 64


def walk(D0, s0, r, h, lbc, ubc, amax):
    """Exact max of the concave piecewise-linear D(α) = D0 + ∫ slope, α in [0, amax].
    Returns (Dmax, first_block_alpha, first_block_type, alpha_at_max)."""
    if s0 <= 0:
        return D0, 0.0, "no_slope", 0.0
    free = lbc < ubc
    # free columns change slope when r_i + α h_i crosses 0
    m1 = free & (r < 0) & (h > 0)
    m2 = free & (r > 0) & (h < 0)
    al = np.concatenate([-r[m1] / h[m1], -r[m2] / h[m2]])
    dl = np.concatenate([-h[m1], h[m2]])
    keep = al < amax
    al, dl = al[keep], dl[keep]
    o = np.argsort(al, kind="stable")
    al, dl = al[o], dl[o]
    # first blocking event
    tol = 1e-12
    if len(al) == 0:
        fb = amax; ftype = "price_zero" if np.isfinite(amax) else "none"
    else:
        fb = al[0]
        near = np.sum(np.abs(al - al[0]) <= tol * (1 + al[0]))
        if np.isfinite(amax) and abs(amax - al[0]) <= tol * (1 + al[0]):
            ftype = "multiple"
        else:
            ftype = "multiple" if near > 1 else "reduced_cost"
    slopes = s0 + np.concatenate([[0.0], np.cumsum(dl)])          # slope on [a_k, a_{k+1}]
    pts = np.concatenate([[0.0], al])
    stop = np.flatnonzero(slopes <= 0)
    if len(stop):
        k = stop[0]                                                 # slope <= 0 from pts[k] on
        seg = np.diff(pts[:k + 1])
        D = D0 + float(np.sum(slopes[:k] * seg))
        return D, fb, ftype, float(pts[k])
    if not np.isfinite(amax):
        return np.inf, fb, ftype, np.inf                            # unbounded child dual (infeasible child)
    seg = np.diff(np.concatenate([pts, [amax]]))
    return D0 + float(np.sum(slopes * seg)), fb, ftype, float(amax)


def child_eval(A, b, c, y, r, lb, ub, v, p, j, d):
    """Best child (x_j = d) dual bound along y + α p."""
    lbc, ubc = lb.copy(), ub.copy(); lbc[j] = ubc[j] = d
    h = -(p @ A)
    tau0 = np.minimum(lbc * r, ubc * r)
    D0 = b @ y + tau0.sum()
    fixed = lbc == ubc
    s0 = b @ p + float(np.sum(lbc[fixed] * h[fixed]))
    fr = ~fixed
    s0 += float(np.sum(np.where(r[fr] < 0, h[fr], np.where(r[fr] == 0, np.minimum(h[fr], 0), 0.0))))
    neg = p < 0
    amax = float(np.min(-y[neg] / p[neg])) if neg.any() else np.inf
    Dm, fb, ft, am = walk(D0, s0, r, h, lbc, ubc, amax)
    lift_fb = s0 * fb if (s0 > 0 and np.isfinite(fb)) else 0.0
    return dict(D0=D0, s0=s0, Dmax=Dm, lift=max(0.0, Dm - v), fb=fb, ftype=ft, lift_fb=max(0.0, lift_fb), amax=amax)


def cg2(K, a):
    x = np.zeros_like(a); rr = a.copy(); pp = rr.copy()
    for _ in range(2):
        Kp = K @ pp
        al = (rr @ rr) / (pp @ Kp)
        x = x + al * pp
        rn = rr - al * Kp
        pp = rn + (rn @ rn) / (rr @ rr) * pp
        rr = rn
    return x


def instance_job(args):
    seed, rows = args
    from tools.run_benchmark import instance
    A, b, c = instance("medium", seed, 0)
    A = np.asarray(A, np.float64); b = np.asarray(b, np.float64); c = np.asarray(c, np.float64)
    d = np.load(f"checkpoints/stage3/medium_{seed}.npz")
    n = A.shape[1]
    Y = d["par_y"].astype(np.float64)
    X = d["par_x"].astype(np.float64)
    bits = np.unpackbits(d["par_bits"], axis=1)[:, :2 * n].reshape(-1, 2, n).astype(bool)
    out = []
    for t in rows:
        y = Y[t].copy()
        bord_y = int(((y > Y_ZERO) & (y <= Y_POS)).sum())
        y[y <= Y_ZERO] = 0.0
        lb = bits[t, 0].astype(np.float64); ub = 1.0 - bits[t, 1].astype(np.float64)
        r = c - A.T @ y
        bord_r = int(((np.abs(r) > R_BORDER[0]) & (np.abs(r) < R_BORDER[1])).sum())
        r[np.abs(r) <= R_ZERO] = 0.0
        v = float(d["v"][t])
        eps = abs(b @ y + np.minimum(lb * r, ub * r).sum() - v)
        thr = max(LIFT_ABS, REC_MULT * eps)
        x = X[t]
        P = np.flatnonzero(y > Y_POS)
        F = np.flatnonzero((lb < ub) & (x > 1e-6) & (x < 1 - 1e-6))
        M = A[np.ix_(P, F)]
        K = M @ M.T + LAM * np.eye(len(P))
        top = d["top"][t]
        rec = dict(seed=seed, t=int(t), eps=eps, thr=thr, bord_y=bord_y, bord_r=bord_r, nP=len(P), nF=len(F), cand=[])
        # historical price vectors (full), previous HIST recorded nodes
        hs = Y[max(0, t - HIST):t].copy(); hs[hs <= Y_ZERO] = 0.0
        for q in range(3):
            j = int(top[q])
            if j < 0:
                rec["cand"].append(None); continue
            g = d["kid_graw"][t, q].astype(np.float64)           # [up, down]
            cr = {}
            a = A[P, j]
            dirs = {}
            if a.sum() > 0:
                dirs["local"] = a / (a @ a)
                Ku = np.linalg.solve(K, a); dirs["exact"] = Ku / (a @ Ku)
                Kc = cg2(K, a); dirs["cg2"] = Kc / (a @ Kc)
                cr["cos_exact_cg2"] = float(dirs["exact"] @ dirs["cg2"] / np.linalg.norm(dirs["exact"]) / np.linalg.norm(dirs["cg2"]))
                cr["cos_exact_local"] = float(dirs["exact"] @ a / np.linalg.norm(dirs["exact"]) / np.linalg.norm(a))
            for name, pP in dirs.items():
                p = np.zeros_like(y); p[P] = pP
                cr[name] = [child_eval(A, b, c, y, r, lb, ub, v, -p, j, 1.0),     # up: -p
                            child_eval(A, b, c, y, r, lb, ub, v, p, j, 0.0)]      # down: +p
            # historical segments: best of HIST per side
            best = [None, None]
            for yo in hs:
                p = yo - y
                for side, dd in ((0, 1.0), (1, 0.0)):
                    e = child_eval(A, b, c, y, r, lb, ub, v, p, j, dd)
                    if best[side] is None or e["lift"] > best[side]["lift"]:
                        best[side] = e
            if best[0] is not None:
                cr["hist"] = best
            cr["g"] = g.tolist()
            rec["cand"].append(cr)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/stage4/stage4a_raw.json")
    a = ap.parse_args()
    import tools.stage3_train as T
    raw = dict(np.load(T.DATA))
    seeds = raw["seed"]
    # within-instance record index of each dataset row
    idx = np.zeros(len(seeds), int)
    for s in np.unique(seeds):
        k = np.flatnonzero(seeds == s); idx[k] = np.arange(len(k))
    rng = np.random.default_rng(4040)
    jobs = {}
    for par in (0, 1):                                   # A-3 trajectory (even), SB3 (odd)
        pool = np.flatnonzero(np.isin(seeds, TRAIN) & (seeds % 2 == par))
        for i in rng.choice(pool, N_SAMPLE, replace=False):
            jobs.setdefault(int(seeds[i]), []).append(int(idx[i]))
    for s in SELECT:
        jobs[s] = list(range(int((seeds == s).sum())))
    tasks = [(s, sorted(v)) for s, v in jobs.items()]
    # split long selection instances into chunks for balance
    chunks = []
    for s, v in tasks:
        for k in range(0, len(v), 250):
            chunks.append((s, v[k:k + 250]))
    res = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(instance_job, chunks)):
            res.extend(r)
            print(f"[{i + 1}/{len(chunks)}]", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), default=float)
    print("records", len(res))


if __name__ == "__main__":
    main()
