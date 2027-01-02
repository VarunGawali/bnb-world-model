"""Exploratory root LP screen. PYTHONPATH=. python tools/intervention_screen.py
No neural checkpoint, pruning, solver changes or training. JSON lines on stdout.
"""

from bnb_wm.threads import limit

limit()
import json
from time import perf_counter
import highspy as hs
import numpy as np
from scipy.sparse import csr_matrix
from tools.run_benchmark import instance, instance_hash
from bnb_wm.threads import runtime_info, check

OK = hs.HighsStatus.kOk
B = hs.HighsBasisStatus.kBasic


def require(status):
    if status != OK:
        raise RuntimeError(str(status))


def build(A, c):
    h = hs.Highs()
    for key, val in [
        ("output_flag", False),
        ("presolve", "off"),
        ("threads", 1),
        ("solver", "simplex"),
    ]:
        require(h.setOptionValue(key, val))
    m, n = A.shape
    M = csr_matrix(A)
    require(h.addCols(n, c, np.zeros(n), np.ones(n), 0, [], [], []))
    require(
        h.addRows(
            m, np.ones(m), np.full(m, hs.kHighsInf), M.nnz, M.indptr, M.indices, M.data
        )
    )
    return h


def solve(h, basis=None, cap=1000000, strategy=-1):
    require(h.clearSolver())
    require(h.setOptionValue("simplex_iteration_limit", cap))
    require(h.setOptionValue("simplex_dual_edge_weight_strategy", strategy))
    t = perf_counter()
    if basis is not None:
        require(h.setBasis(basis))
    status = h.run()
    ms = 1000 * (perf_counter() - t)
    optimal = h.getModelStatus() == hs.HighsModelStatus.kOptimal
    if not optimal:
        assert (
            cap < 1000000 and h.getModelStatus() == hs.HighsModelStatus.kIterationLimit
        )
    else:
        require(status)
    b = h.getBasis()
    assert b.valid
    return b, [h.getInfo().simplex_iteration_count, round(ms, 4)]


def split(A, c, j, prices, prior=()):
    # Integer micro-units. For each side d, pay for excess coefficients
    # via x_i <= 1. Both sides use the SAME coefficients except at j.
    scale = 10**6
    Y = np.rint(np.maximum(prices, 0) * scale).astype(np.int64)
    assert Y.max() < 10**10 and max(A.shape) <= 2000
    V = Y[:, : len(A)] @ A
    beta = Y[:, : len(A)].sum(axis=1)
    for i, (a, b) in enumerate(prior, len(A)):
        # Prior rows are in micro-units. Round LHS up and RHS down.
        for d in [0, 1]:
            q = int(Y[d, i])
            assert max(int(np.abs(a).max()), abs(b)) * q < 2**61
            V[d] += (q * a + scale - 1) // scale
            beta[d] += q * b // scale
    w = np.minimum(np.rint(scale * c).astype(np.int64), V.max(axis=0))
    beta[1] -= V[1, j]
    V[:, j] = w[j] = 0
    beta -= np.maximum(V - w, 0).sum(axis=1)
    w[j] = beta[0] - beta[1]
    return w, int(beta[0])


def apply(h, parent, cuts):
    for w, rhs in cuts:
        I = np.flatnonzero(w)
        require(h.addRow(rhs, hs.kHighsInf, len(I), I, w[I]))
    ext = hs.HighsBasis()
    ext.col_status = parent.col_status
    ext.row_status = parent.row_status + [B] * len(cuts)
    solve(h, ext)
    v = h.getObjectiveValue()
    require(
        h.deleteRows(len(cuts), np.arange(h.getNumRow() - len(cuts), h.getNumRow()))
    )
    return v


def screen(tier, seed):
    A, b, c = instance(tier, seed, 0)
    h = build(A, c)
    parent, _ = solve(h)
    root = h.getObjectiveValue()
    x = np.asarray(h.getSolution().col_value)
    info = runtime_info(h)
    assert not check(info), info
    # Interleaved methods. Restart every solve from an explicit basis.
    rng = np.random.default_rng(seed)
    results, cuts = [], []
    for j in np.argsort(abs(x - 0.5), kind="stable")[:6]:
        j = int(j)
        assert 1e-6 < x[j] < 1 - 1e-6
        prices, vs, arms = [], [], []
        for d in [0, 1]:
            require(h.changeColBounds(j, d, d))
            final, _ = solve(h, parent)
            v = h.getObjectiveValue()
            vs.append(v)
            prices.append(h.getSolution().row_dual)
            bases = {
                "parent": parent,
                "final": final,
                "dantzig": parent,
                "devex": parent,
            }
            for k in [8, 32]:
                bases[str(k)], _ = solve(h, parent, k)
            out = {}
            for key in rng.permutation(list(bases)):
                _, out[str(key)] = solve(
                    h, bases[key], strategy={"dantzig": 0, "devex": 1}.get(key, -1)
                )
                assert abs(h.getObjectiveValue() - v) < 1e-6
            arms.append(out)
        require(h.changeColBounds(j, 0, 1))
        w, rhs = split(A.astype(np.int64), c, j, np.array(prices))
        cut = (w / 1e6, rhs / 1e6)
        after = apply(h, parent, [cut])
        assert root - 1e-6 <= after <= min(vs) + 1e-6
        cuts.append(cut)
        results.append(
            dict(
                j=j,
                x=x[j],
                child=vs,
                single=after,
                nnz=int(np.count_nonzero(w)),
                work=arms,
            )
        )
    batch = apply(h, parent, cuts)
    assert batch >= max(r["single"] for r in results) - 1e-6
    return dict(
        tier=tier,
        seed=seed,
        hash=instance_hash(A, b, c),
        root=root,
        batch=batch,
        splits=results,
        threads=info,
        highs=h.version(),
        numpy=np.__version__,
    )


if __name__ == "__main__":
    for tier in ["medium", "hard"]:
        for seed in range(1600, 1605):
            print(json.dumps(screen(tier, seed)), flush=True)
