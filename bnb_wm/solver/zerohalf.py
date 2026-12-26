"""
zerohalf.py — {0,1/2}-Chvátal–Gomory cuts from the original Set Cover rows.

For binary Set Cover  A x >= 1,  A ∈ {0,1}^{m×n},  x ∈ {0,1}^n,  any row subset
S with |S| odd gives the globally valid inequality

    Σ_j ceil(d_j / 2) x_j  >=  (|S| + 1) / 2,     d_j = Σ_{i∈S} A_ij

(sum the rows, halve, round the left coefficients up since x >= 0, then round
the right-hand side up by integrality). At an LP point x* its violation is

    viol(S) = ( 1 - Σ_{i∈S} s_i - Σ_{j: d_j odd} x*_j ) / 2,   s_i = A_i x* - 1,

so a violated cut needs near-tight rows whose odd columns carry little LP
mass. Two separators:

  separate_heuristic  greedy add/swap search from tight seed rows (cheap)
  separate_exact      MIP that minimises Σ s_i y_i + Σ x*_j p_j over odd row
                      sets (offline reference; finds the most violated cut)

Cuts are returned as (lhs, rhs) meaning lhs @ x >= rhs, the convention of
bnb_wm/solver/gomory.py.
"""

from __future__ import annotations

import numpy as np


def cut_from_rows(A: np.ndarray, rows) -> tuple[np.ndarray, float]:
    rows = list(rows)
    d = A[rows].sum(axis=0)
    return np.ceil(d / 2.0), float((len(rows) + 1) // 2)


def violation(A, x, rows) -> float:
    lhs, rhs = cut_from_rows(A, rows)
    return float(rhs - lhs @ x)


def separate_heuristic(A: np.ndarray, x: np.ndarray, max_cuts: int = 50,
                       max_rows: int = 9, max_seeds: int = 200,
                       eps: float = 1e-6, slack_cap: float = 0.5):
    """Greedy odd-set search. Returns a list of (lhs, rhs, rows, viol), most
    violated first, deduplicated."""
    A = np.asarray(A, dtype=np.float64)
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    s = A @ x - 1.0
    pos = x > eps
    cand_rows = np.flatnonzero(s < slack_cap)
    if len(cand_rows) == 0:
        return []
    row_sets = {int(i): set(np.flatnonzero((A[i] > 0) & pos).tolist()) for i in cand_rows}
    col_rows: dict[int, list[int]] = {}
    for i, cols in row_sets.items():
        for j in cols:
            col_rows.setdefault(j, []).append(i)

    seeds = cand_rows[np.argsort(s[cand_rows])][:max_seeds]
    found = {}
    for seed in seeds:
        seed = int(seed)
        S = {seed}
        odd = set(row_sets[seed])
        slack = s[seed]
        for _ in range(max_rows - 1):
            mass = sum(x[j] for j in odd)
            # rows touching the current odd set are the ones that can cancel it
            neigh = {i for j in odd for i in col_rows.get(j, ()) if i not in S}
            best, best_val = None, None
            for i in neigh:
                new_odd = odd ^ row_sets[i]
                val = slack + s[i] + sum(x[j] for j in new_odd)
                if best_val is None or val < best_val:
                    best, best_val = i, val
            if best is None or best_val >= slack + mass + 1.0:  # no progress possible
                break
            S.add(best)
            odd ^= row_sets[best]
            slack += s[best]
            if len(S) % 2 == 1:
                v = (1.0 - slack - sum(x[j] for j in odd)) / 2.0
                if v > eps:
                    key = tuple(sorted(S))
                    if key not in found:
                        found[key] = v
    out = []
    for rows, v in sorted(found.items(), key=lambda kv: -kv[1]):
        lhs, rhs = cut_from_rows(A, rows)
        true_v = float(rhs - lhs @ x)
        if true_v > eps:
            out.append((lhs, rhs, rows, true_v))
    # drop exact duplicates of the inequality
    uniq, seen = [], set()
    for lhs, rhs, rows, v in out:
        k = (lhs.tobytes(), rhs)
        if k not in seen:
            seen.add(k)
            uniq.append((lhs, rhs, rows, v))
        if len(uniq) >= max_cuts:
            break
    return uniq


def separate_fast(A: np.ndarray, x: np.ndarray, max_cuts: int = 50,
                  max_rows: int = 9, max_seeds: int = 200,
                  eps: float = 1e-6, slack_cap: float = 0.5):
    """Vectorised version of separate_heuristic: all seeds are extended in
    parallel; one sparse product per step scores every (seed, row) pair.

    For seed state (odd set o over positive columns, row set S, slack sum),
    adding row i changes the objective  slack + mass(odd)  by
        s_i + mass(B_i) - 2 * w·(o ∧ B_i),
    computed for all seeds and rows as  s + rowmass - 2 * (O ⊙ w) @ Bᵀ.
    Only rows that touch the current odd set are eligible (as in the
    reference heuristic). Same output format as separate_heuristic."""
    import scipy.sparse as sp
    A = np.asarray(A, dtype=np.float64)
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    s = A @ x - 1.0
    pos = np.flatnonzero(x > eps)
    R = np.flatnonzero(s < slack_cap)
    if len(R) == 0 or len(pos) == 0:
        return []
    w = x[pos]
    B = sp.csr_matrix((A[np.ix_(R, pos)] > 0).astype(np.float64))     # |R| x |P|
    BT = B.T.tocsr()
    sR = s[R]
    rowmass = np.asarray(B @ w).ravel()

    order = np.argsort(sR)[:max_seeds]                   # seed = local row index
    n_s = len(order)
    O = B[order].toarray().astype(bool)                  # odd-set indicator
    inS = np.zeros((n_s, len(R)), dtype=bool)
    inS[np.arange(n_s), order] = True
    slack = sR[order].copy()
    mass = O.astype(np.float64) @ w
    size = np.ones(n_s, dtype=int)
    alive = np.ones(n_s, dtype=bool)
    found = {}

    for _ in range(max_rows - 1):
        if not alive.any():
            break
        Ow = O * w                                        # [n_s, P]
        overlap = (sp.csr_matrix(Ow) @ BT).toarray()        # [n_s, |R|]
        touch = (sp.csr_matrix(O.astype(np.float64)) @ BT).toarray() > 0
        delta = sR[None, :] + rowmass[None, :] - 2.0 * overlap
        delta[inS | ~touch] = np.inf
        delta[~alive] = np.inf
        best = np.argmin(delta, axis=1)
        bval = delta[np.arange(n_s), best]
        # no progress possible (same rule as the reference heuristic)
        ok = np.isfinite(bval) & (bval < 1.0) & alive
        alive &= ok
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            break
        rows_b = best[idx]
        O[idx] ^= B[rows_b].toarray().astype(bool)
        inS[idx, rows_b] = True
        slack[idx] += sR[rows_b]
        mass[idx] = O[idx].astype(np.float64) @ w
        size[idx] += 1
        odd = idx[size[idx] % 2 == 1]
        v = (1.0 - slack[odd] - mass[odd]) / 2.0
        for k in odd[v > eps]:
            key = tuple(sorted(R[np.flatnonzero(inS[k])].tolist()))
            if key not in found:
                found[key] = float((1.0 - slack[k] - mass[k]) / 2.0)

    out, seen = [], set()
    for rows, v in sorted(found.items(), key=lambda kv: -kv[1]):
        lhs, rhs = cut_from_rows(A, rows)
        true_v = float(rhs - lhs @ x)
        if true_v <= eps:
            continue
        k = (lhs.tobytes(), rhs)
        if k in seen:
            continue
        seen.add(k)
        out.append((lhs, rhs, rows, true_v))
        if len(out) >= max_cuts:
            break
    return out


def separate_exact(A: np.ndarray, x: np.ndarray, time_limit: float = 30.0,
                   eps: float = 1e-6, n_cuts: int = 1):
    """Most violated original-row zero-half cut via a small MIP (SCIP).
    Returns up to n_cuts (lhs, rhs, rows, viol), using no-good constraints to
    enumerate further cuts. Offline reference only."""
    import pyscipopt as ps
    A = np.asarray(A, dtype=np.float64)
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    m, n = A.shape
    s = A @ x - 1.0
    rows = np.flatnonzero(s < 1.0 - eps)          # rows with slack >= 1 never help
    cols = np.flatnonzero(A[rows].sum(axis=0) > 0)
    mdl = ps.Model()
    mdl.hideOutput(True)
    mdl.setParam("limits/time", float(time_limit))
    mdl.setParam("parallel/maxnthreads", 1)
    y = {i: mdl.addVar(vtype="B", obj=float(s[i])) for i in rows}
    p = {j: mdl.addVar(vtype="B", obj=float(x[j])) for j in cols}
    t = {j: mdl.addVar(vtype="I", lb=0) for j in cols}
    k = mdl.addVar(vtype="I", lb=0)
    for j in cols:
        rr = [i for i in rows if A[i, j] > 0]
        mdl.addCons(ps.quicksum(y[i] for i in rr) == 2 * t[j] + p[j])
    mdl.addCons(ps.quicksum(y.values()) == 2 * k + 1)
    out = []
    for _ in range(n_cuts):
        mdl.optimize()
        if mdl.getNSols() == 0:
            break
        val = mdl.getObjVal()
        if val >= 1.0 - 2 * eps:
            break
        S = [i for i in rows if mdl.getVal(y[i]) > 0.5]
        lhs, rhs = cut_from_rows(A, S)
        v = float(rhs - lhs @ x)
        if v <= eps:
            break
        out.append((lhs, rhs, tuple(S), v))
        if len(out) >= n_cuts:
            break
        mdl.freeTransform()
        mdl.addCons(ps.quicksum(1 - y[i] for i in S) +
                    ps.quicksum(y[i] for i in rows if i not in S) >= 1)
    return out
