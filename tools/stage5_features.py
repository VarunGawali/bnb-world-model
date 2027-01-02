"""
Stage 5 entity features and labels (docs/research/stage5-economic-transition.md).
Computed once from stored parent states; shared by EW, EW-agg and DP.

    PYTHONPATH=. python tools/stage5_features.py --workers 4     # -> checkpoints/stage5/feat_<seed>.npz

Per recorded parent t and top-3 candidate q (down child only):
  rows  (all positively priced parent rows, padded to PMAX): base [y, s, deg] and
        candidate [incident, pressure p, deficit d]
  cols  (top K_COL by parent reduced cost, 1/(|r|+1e-3); amendment F): [r, x, q, (Aᵀd), u-x, |r|]
  labels (matched chosen down children only; NaN elsewhere):
        row child slack s'_i, column movement m_k (x'_k - l_k if r_k > 0, u_k - x'_k if r_k < 0),
        residual = stored (R+ + R-) - Σ_{K_COL} |r_k| m_k
"""
from bnb_wm.threads import limit
limit()
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import tools.stage4a2_checks as S

PMAX, K_COL, EPS = 200, 48, 0.01
OUT = Path("checkpoints/stage5")


def job(seed):
    A, b, c, d, bits = S.load(seed)
    m, n = A.shape
    Acsr = sp.csr_matrix(A); AT = sp.csr_matrix(A.T)
    deg = A.sum(1)
    N = len(d["v"])
    matched = {(t, j): u for (t, u, side, j) in S.match(d, bits) if side == 1}
    f32 = np.float32
    rows_base = np.zeros((N, PMAX, 3), f32); rows_mask = np.zeros((N, PMAX), bool)
    rows_cand = np.zeros((N, 3, PMAX, 3), f32)
    cols = np.zeros((N, 3, K_COL, 6), f32)
    lab_row = np.full((N, 3, PMAX), np.nan, f32); lab_col = np.full((N, 3, K_COL), np.nan, f32)
    lab_res = np.full((N, 3), np.nan, f32)
    nP = np.zeros(N, np.int32); overflow = 0
    for t in range(N):
        y = d["par_y"][t].astype(np.float64); y[y <= S.Y_ZERO] = 0.0
        x = d["par_x"][t].astype(np.float64)
        lb = bits[t, 0].astype(np.float64); ub = 1.0 - bits[t, 1].astype(np.float64)
        r = c - AT @ y; r[np.abs(r) <= S.R_ZERO] = 0.0
        s = Acsr @ x - b
        P = np.flatnonzero(y > S.Y_POS)
        if len(P) > PMAX:
            overflow += 1; P = P[np.argsort(-y[P])[:PMAX]]
        k = len(P); nP[t] = k
        rows_base[t, :k] = np.stack([y[P], s[P], deg[P]], 1); rows_mask[t, :k] = True
        free = lb < ub
        fr = free & (x > 1e-6) & (x < 1 - 1e-6)
        elig = free & ((r > 0) | fr)
        cap = ub - x
        for q in range(3):
            j = int(d["top"][t, q])
            if j < 0:
                continue
            aj = A[:, j]
            dv = np.maximum(x[j] * aj - s, 0.0)
            atd = AT @ dv
            qk = np.where(elig, atd * cap / (EPS + np.maximum(r, 0.0)), 0.0); qk[j] = 0.0
            p = Acsr @ qk
            rows_cand[t, q, :k] = np.stack([aj[P], p[P], dv[P]], 1)
            score = np.where(free & (r != 0), 1.0 / (np.abs(r) + 1e-3), -1.0); score[j] = -2.0   # amendment F: reduced-cost selection
            K = np.argpartition(-score, K_COL)[:K_COL]
            cols[t, q] = np.stack([r[K], x[K], qk[K], atd[K], cap[K], np.abs(r[K])], 1)
            u = matched.get((t, j))
            if u is not None:
                xc = d["par_x"][u].astype(np.float64)
                sc = Acsr @ xc - b
                lab_row[t, q, :k] = np.maximum(sc[P], 0.0)
                mv = np.where(r[K] > 0, xc[K] - lb[K], np.where(r[K] < 0, ub[K] - xc[K], 0.0))
                lab_col[t, q] = np.maximum(mv, 0.0)
                Rtot = float(d["comp"][t, q, 1, 2] + d["comp"][t, q, 1, 3])
                lab_res[t, q] = max(0.0, Rtot - float(np.sum(np.abs(r[K]) * np.maximum(mv, 0.0))))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"feat_{seed}.npz", rows_base=rows_base, rows_mask=rows_mask, rows_cand=rows_cand, cols=cols,
                        lab_row=lab_row, lab_col=lab_col, lab_res=lab_res, nP=nP)
    return seed, N, int(nP.max()), overflow, int(np.isfinite(lab_res).sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(job, list(range(1600, 1650))):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
