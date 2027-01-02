"""
Path E — CG separation headroom (docs/research/cg-headroom.md; pre-registered).

    PYTHONPATH=. python tools/cg_headroom.py --workers 4 --out results/interventions/cg_headroom.jsonl

Per instance: root LP, SCIP reference, rank-1 CG rounds for k in {2,3,4,5} and
continuous multipliers, a higher-rank continuous track, and a zero-half control.
Every cut is rebuilt in exact integer arithmetic from rational multipliers.
"""
from bnb_wm.threads import limit
limit()
import argparse, json, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROUNDS, CUTS, VIOL, COS, SEP_TL, QCONT = 5, 10, 0.01, 0.9, 30.0, 1000
REF_TL = {"medium": 120.0, "hard": 300.0}


def build_cut(Aint, bint, w, t, supp, Q):
    """Exact CG cut ceil((wA - t)/Q) x >= ceil((w b - Σt)/Q); w, t nonneg integers."""
    num = Aint.T @ w                                   # int64
    num = num.copy()
    num[supp] -= t
    alpha = -((-num) // Q)                             # ceil division
    nb = int(bint @ w) - int(t.sum())
    beta = -((-nb) // Q)
    return alpha.astype(np.int64), int(beta)


def separate(Aint, bint, x, k, tl, seeds=()):
    """CG-MIP: maximise violation. k = int (multipliers in {0..k-1}/k) or 'cont'. Returns cuts, best viol, dual bound."""
    import pyscipopt as ps
    m_, n = Aint.shape
    supp = np.flatnonzero(x > 1e-9)
    M = ps.Model(); M.hideOutput(True)
    M.setParam("limits/time", tl); M.setParam("parallel/maxnthreads", 1)
    M.setParam("limits/maxsol", 200)
    M.setHeuristics(ps.SCIP_PARAMSETTING.AGGRESSIVE)     # amendment 1: aggressive primal heuristics
    if k == "cont":
        u = [M.addVar(lb=0, ub=0.999) for _ in range(m_)]
        v = [M.addVar(lb=0, ub=0.999) for _ in supp]
        scale = 1.0
    else:
        u = [M.addVar(vtype="I", lb=0, ub=k - 1) for _ in range(m_)]
        v = [M.addVar(vtype="I", lb=0, ub=k - 1) for _ in supp]
        scale = float(k)
    cols = [np.flatnonzero(Aint[:, j]) for j in supp]
    alpha = []
    for c_i, j in enumerate(supp):
        a = M.addVar(vtype="I", lb=-2, ub=int(Aint[:, j].max()) * m_ + 1)
        M.addCons(scale * a >= ps.quicksum(float(Aint[i, j]) * u[i] for i in cols[c_i]) - v[c_i])
        alpha.append(a)
    beta = M.addVar(vtype="I", lb=-2, ub=int(bint.max()) * m_ + 1)
    rhs = ps.quicksum(float(bint[i]) * u[i] for i in range(m_) if bint[i] != 0) - ps.quicksum(v)
    if k == "cont":
        M.addCons(beta <= rhs + 1 - 1e-4)
    else:
        M.addCons(scale * beta <= rhs + k - 1)
    M.setObjective(beta - ps.quicksum(float(x[j]) * alpha[ci] for ci, j in enumerate(supp)), "maximize")
    # amendment 1: seed with heuristic zero-half cuts (row sets R): u_i = 1/2 on R (k even or continuous)
    if k == "cont" or (isinstance(k, int) and k % 2 == 0):
        for R in seeds:
            sol = M.createSol()
            half = 0.5 if k == "cont" else k // 2
            for i in R:
                M.setSolVal(sol, u[i], half)
            wv = np.zeros(m_); wv[list(R)] = 0.5
            ua = Aint[:, supp].T @ wv
            for ci in range(len(supp)):
                M.setSolVal(sol, alpha[ci], float(np.ceil(ua[ci] - 1e-9)))
            M.setSolVal(sol, beta, float(np.ceil(0.5 * bint[list(R)].sum() - 1e-9)))
            M.addSol(sol, free=True)
    M.optimize()
    dual = float(M.getDualbound()) if M.getNSols() > 0 or M.getStatus() != "infeasible" else 0.0
    cuts, best = [], 0.0
    Q = QCONT if k == "cont" else k
    seen = set()
    # amendment 1: the seed cuts themselves (valid k=2 CG cuts) join the candidate pool for even k / continuous
    if k == "cont" or (isinstance(k, int) and k % 2 == 0):
        for R in seeds:
            w = np.zeros(m_, np.int64); w[list(R)] = 1
            al, be = build_cut(Aint, bint, w, np.zeros(len(supp), np.int64), supp, 2)
            viol = be - float(al @ x)
            key = (tuple(al.tolist()), be)
            if viol >= VIOL and key not in seen:
                seen.add(key); cuts.append((al, be, viol))
            best = max(best, viol)
    n_seed = len(cuts); best_seed = best; best_mip = 0.0
    for sol in M.getSols():
        uw = np.array([M.getSolVal(sol, ui) for ui in u]); vw = np.array([M.getSolVal(sol, vi) for vi in v])
        if k == "cont":
            w = np.floor(uw * Q + 1e-9).astype(np.int64); t = np.floor(vw * Q + 1e-9).astype(np.int64)
        else:
            w = np.rint(uw).astype(np.int64); t = np.rint(vw).astype(np.int64)
        if w.sum() == 0:
            continue
        al, be = build_cut(Aint, bint, w, t, supp, Q)
        viol = be - float(al @ x)
        key = (tuple(al.tolist()), be)
        if viol >= VIOL and key not in seen:
            seen.add(key)
            cuts.append((al, be, viol))
        best = max(best, viol); best_mip = max(best_mip, viol)
    cuts.sort(key=lambda z: -z[2] / max(np.linalg.norm(z[0]), 1e-9))
    chosen = []
    for al, be, vi in cuts:
        if all(abs(al @ c[0]) / (np.linalg.norm(al) * np.linalg.norm(c[0]) + 1e-12) < COS for c in chosen):
            chosen.append((al, be, vi))
        if len(chosen) >= CUTS:
            break
    separate.last = dict(n_seed_cuts=n_seed, n_mip_cuts=len(cuts) - n_seed, best_seed=best_seed, best_mip=best_mip)
    return chosen, best, dual, M.getStatus()


def lp_solver(A, b, c):
    from tools.zerohalf_rounds import LP
    return LP(A, b, c)


def timed_solve(lp):
    t = time.perf_counter(); v, x = lp.solve(); ms = 1e3 * (time.perf_counter() - t)
    return v, x, ms, int(lp.h.getInfo().simplex_iteration_count)


def track(A, b, c, k, higher, L0, U):
    Aint = A.astype(np.int64); bint = np.asarray(b).astype(np.int64)
    lp = lp_solver(A, b, c)
    v, x, _, _ = timed_solve(lp)
    rows_A, rows_b = Aint.copy(), bint.copy()
    rec = []
    for rd in range(ROUNDS):
        t0 = time.perf_counter()
        from bnb_wm.solver.zerohalf import separate_heuristic
        seeds = [tuple(int(i) for i in z[2]) for z in separate_heuristic(np.asarray(A), x, max_cuts=20)]
        cuts, best, dual, st = separate(rows_A if higher else Aint, rows_b if higher else bint, x, k, SEP_TL, seeds)
        sep_s = time.perf_counter() - t0
        extra = dict(separate.last)
        if not cuts:
            rec.append(dict(round=rd, cuts=0, best_viol=best, dual=dual, status=st, sep_s=sep_s, lb=v, gap=100 * (v - L0) / (U - L0), **extra))
            break
        lp.add([(cc[0].astype(float), float(cc[1])) for cc in cuts])
        v, x, ms, it = timed_solve(lp)
        nnz = [int(np.count_nonzero(cc[0])) for cc in cuts]
        C = np.array([cc[0] for cc in cuts], float)
        Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
        cos = (Cn @ Cn.T)[np.triu_indices(len(cuts), 1)]
        rec.append(dict(round=rd, cuts=len(cuts), best_viol=best, dual=dual, status=st, sep_s=sep_s, lb=v,
                        gap=100 * (v - L0) / (U - L0), nnz_mean=float(np.mean(nnz)), cos_max=float(cos.max()) if len(cos) else 0.0,
                        lp_ms=ms, lp_iters=it, **extra))
        if higher:
            rows_A = np.vstack([rows_A, np.array([cc[0] for cc in cuts])]); rows_b = np.r_[rows_b, [cc[1] for cc in cuts]]
        track.last_cuts = getattr(track, "last_cuts", []) + cuts
    return rec


def zerohalf_track(A, b, c, L0, U):
    from bnb_wm.solver.zerohalf import separate_heuristic
    lp = lp_solver(A, b, c); v, x, _, _ = timed_solve(lp); rec = []
    for rd in range(ROUNDS):
        cuts = separate_heuristic(np.asarray(A), x, max_cuts=CUTS)
        if not cuts:
            rec.append(dict(round=rd, cuts=0, lb=v, gap=100 * (v - L0) / (U - L0))); break
        lp.add([(cc[0], cc[1]) for cc in cuts]); v, x, ms, it = timed_solve(lp)
        rec.append(dict(round=rd, cuts=len(cuts), lb=v, gap=100 * (v - L0) / (U - L0), lp_ms=ms))
    return rec


def job(args):
    tier, seed = args
    from tools.run_benchmark import instance
    from tools.cut_opportunity import scip_reference
    A, b, c = instance(tier, seed, 0)
    lp = lp_solver(A, b, c); L0, xr, _, _ = timed_solve(lp)
    t0 = time.perf_counter(); U, opt = scip_reference(A, b, c, REF_TL[tier]); ref_s = time.perf_counter() - t0
    out = dict(tier=tier, seed=seed, L0=L0, U=U, U_optimal=opt, ref_s=ref_s, tracks={})
    # incumbent for validity checks
    allcuts = []
    for k in (2, 3, 4, 5, "cont"):
        track.last_cuts = []
        out["tracks"][f"r1_{k}"] = track(A, b, c, k, False, L0, U)
        allcuts += track.last_cuts
    track.last_cuts = []
    out["tracks"]["hr_cont"] = track(A, b, c, "cont", True, L0, U)
    allcuts += track.last_cuts
    out["tracks"]["zerohalf"] = zerohalf_track(A, b, c, L0, U)
    out["n_cuts_total"] = len(allcuts)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    jobs = [(t, s) for t in ("medium", "hard") for s in range(1600, 1605)]
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}_{j[1]}" in a.only]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["tier"], r["seed"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [j for j in jobs if j not in done]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, jobs):
            with open(out, "a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            best = max((rr[-1]["gap"] for kk, rr in r["tracks"].items() if kk.startswith("r1") and rr), default=0)
            print(r["tier"], r["seed"], f"best rank-1 gap {best:.3f}%", flush=True)


if __name__ == "__main__":
    main()
