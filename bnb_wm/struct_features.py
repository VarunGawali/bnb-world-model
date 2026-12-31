"""
Structural branching features for the Stage 3 response predictors
(docs/research/stage3a-plan.md §8–§10; theory in branch-response-theory.md).

Same 24 features as tools/stage3_collect.STRUCT_NAMES (the collected `S`), computed
with a per-instance static cache so the per-node cost is a few small dense
products:

  static (once per instance, depends only on A):
    AT    (n, m)  column-major constraint matrix
    NB    (n, n)  column-neighbour indicator (share >= 1 row), zero diagonal
    OV    (n, n)  shared-row count / column count of the neighbour, zero diagonal
    R2T   (n, m)  second-hop rows: rows reached through a neighbour, not own rows
  dynamic (once per node, shared by all candidates): slack, tightness, frac mask,
    positive reduced costs, stacked as small row / column summary matrices.
  per candidate: slices of the static rows + a sparse deficit-repair term over the
    candidate's own deficit rows only.

Inputs are cast to float32 first (as stored in the collected data), so the
online and offline features use identical arithmetic (row activity: HiGHS's
value online, A x offline; equal to float32 rounding on the collected data).

`repair=False` (default, the Stage 3 predictor's setting) leaves the last
feature, dn_repair_rc_estimate, at 0: it costs 0.10-0.15 ms per node in the
solver and is dropped from the initial predictor (stage3a-plan.md §10). Arms
use features 0..22.
"""
import numpy as np


class StructCache:
    def __init__(self, A, b):
        A = np.asarray(A, np.float64)
        self.m, self.n = A.shape
        B = (A != 0)
        self.AT = np.ascontiguousarray(B.T.astype(np.float32))           # (n, m)
        import scipy.sparse as sp
        self.Asp = sp.csr_matrix(B.astype(np.float64))                    # (m, n)
        self.b = np.asarray(b, np.float64)
        cnt = B.T.astype(np.float32) @ B.astype(np.float32)               # (n, n) shared rows
        self.colcnt = np.maximum(np.diag(cnt).astype(np.float64), 1.0)
        np.fill_diagonal(cnt, 0.0)
        self.NB = np.ascontiguousarray((cnt > 0).astype(np.float32))
        self.OV = np.ascontiguousarray((cnt / self.colcnt[None, :]).astype(np.float32))  # OV[j, i] = cov_ij / colcnt_i
        reach = (self.NB @ self.AT.astype(np.float32)) > 0                                    # (n, m) rows of neighbours
        self.R2T = np.ascontiguousarray((reach & ~B.T).astype(np.float32))
        # CSR of A for the repair term
        self.rows_ptr = np.r_[0, np.cumsum(B.sum(1))]
        self.rows_col = np.nonzero(B)[1]

    def features(self, x, y, rc, cand, row_act=None, repair=False):
        f32 = np.float32
        x = np.asarray(x, f32).astype(np.float64)
        y = np.asarray(y, f32).astype(np.float64)
        rc = np.asarray(rc, f32).astype(np.float64)
        cand = np.asarray(cand, np.int64)
        k = len(cand)
        # online: HiGHS's own row activity (float32-rounded); offline: A x from the stored x
        row_act = self.Asp @ x if row_act is None else np.asarray(row_act, f32).astype(np.float64)
        s = row_act - self.b
        rcp = np.maximum(rc, 0.0)
        # node-level summaries shared by every candidate: one product per static block
        Vrow = np.empty((4, self.m), f32); Vrow[0] = 1; Vrow[1] = y; Vrow[2] = s < 1e-6; Vrow[3] = s
        Vcol = np.empty((5, self.n), f32); Vcol[0] = 1; Vcol[1] = np.abs(x - np.round(x)) > 1e-6
        Vcol[2] = x; Vcol[3] = x * (1 - x); Vcol[4] = rcp
        Mt = self.AT[cand]                                                 # (k, m) own rows (0/1)
        own = (Vrow @ Mt.T).astype(np.float64)                             # (4, k): n_rows, sum_y, n_tight, sum_slack
        nbr = (Vcol @ self.NB[cand].T).astype(np.float64)                  # (5, k)
        r2 = (Vrow[:3] @ self.R2T[cand].T).astype(np.float64)              # (3, k)
        freed = (Vcol[2] @ self.OV[cand].T).astype(np.float64)             # (k,)
        xj = x[cand]
        nr = self.colcnt[cand]
        Mb = Mt > 0
        dfc = np.maximum(0.0, xj[:, None] - s[None, :]) * Mb               # (k, m) shortfall when x_j -> 0
        dpos = dfc > 1e-9
        crit = ((row_act[None, :] - xj[:, None]) < 1e-9) & Mb
        rep = np.zeros(k)
        if repair:
            ts, rows = np.nonzero(dpos)
            if len(rows):
                st, en = self.rows_ptr[rows], self.rows_ptr[rows + 1]
                ln = en - st
                idx = np.repeat(st - np.cumsum(np.r_[0, ln[:-1]]), ln) + np.arange(ln.sum())
                cols = self.rows_col[idx]
                val = np.where((cols != np.repeat(cand[ts], ln)) & (x[cols] < 1 - 1e-9), rcp[cols], np.inf)
                mn = np.minimum.reduceat(val, np.r_[0, np.cumsum(ln)[:-1]])
                np.add.at(rep, ts, np.where(np.isfinite(mn), dfc[ts, rows] * mn, 0.0))
        out = np.empty((k, 24))
        out[:, 0] = xj; out[:, 1] = rc[cand]; out[:, 2] = nr; out[:, 3] = own[2]; out[:, 4] = own[1]
        out[:, 5] = np.where(Mb, y[None, :], 0.0).max(1); out[:, 6] = own[3] / np.maximum(nr, 1)
        out[:, 7:12] = nbr.T; out[:, 12:15] = r2.T
        out[:, 15] = 1 - xj; out[:, 16] = (1 - xj) * own[1]; out[:, 17] = freed
        out[:, 18] = xj; out[:, 19] = dfc.sum(1); out[:, 20] = dfc @ y; out[:, 21] = dpos.sum(1)
        out[:, 22] = crit.sum(1); out[:, 23] = rep
        return out.astype(np.float32)
