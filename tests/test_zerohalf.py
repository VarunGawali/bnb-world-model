import itertools

import numpy as np
import pytest

from bnb_wm.solver.zerohalf import cut_from_rows, separate_heuristic, separate_exact, separate_fast


def _feasible_points(A):
    n = A.shape[1]
    for bits in itertools.product([0, 1], repeat=n):
        x = np.array(bits, dtype=float)
        if np.all(A @ x >= 1):
            yield x


def _lp(A, c):
    from scipy.optimize import linprog
    r = linprog(c, A_ub=-A, b_ub=-np.ones(A.shape[0]), bounds=[(0, 1)] * A.shape[1],
                method="highs")
    assert r.status == 0
    return r.x


def test_triangle_cut_is_found_and_valid():
    # rows = pairs of {B, C, D}; LP optimum is all 1/2
    A = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=float)
    x = np.full(3, 0.5)
    lhs, rhs = cut_from_rows(A, [0, 1, 2])
    assert rhs == 2.0 and np.allclose(lhs, 1.0)
    for sep in (separate_heuristic(A, x), separate_fast(A, x), separate_exact(A, x)):
        assert sep, "expected a violated zero-half cut"
        lhs, rhs, rows, v = sep[0]
        assert v == pytest.approx(0.5)
        for p in _feasible_points(A):
            assert lhs @ p >= rhs - 1e-9


@pytest.mark.parametrize("seed", range(8))
def test_cuts_valid_on_random_small_covers(seed):
    rng = np.random.default_rng(seed)
    m, n = 14, 11
    A = (rng.random((m, n)) < 0.25).astype(float)
    for i in range(m):
        if A[i].sum() < 2:
            A[i, rng.choice(n, 2, replace=False)] = 1.0
    c = rng.uniform(1, 10, n)
    x = _lp(A, c)
    cuts = separate_heuristic(A, x) + separate_fast(A, x) + separate_exact(A, x, n_cuts=3)
    pts = list(_feasible_points(A))
    for lhs, rhs, rows, v in cuts:
        assert len(rows) % 2 == 1
        assert v > 0
        assert all(lhs @ p >= rhs - 1e-9 for p in pts)


def test_exact_finds_at_least_as_violated_as_heuristic():
    rng = np.random.default_rng(3)
    found_any = False
    for _ in range(10):
        A = (rng.random((20, 14)) < 0.2).astype(float)
        for i in range(20):
            if A[i].sum() < 2:
                A[i, rng.choice(14, 2, replace=False)] = 1.0
        x = _lp(A, rng.uniform(1, 10, 14))
        h = separate_heuristic(A, x)
        e = separate_exact(A, x)
        if h:
            found_any = True
            assert e and e[0][3] >= h[0][3] - 1e-9
    assert found_any


def test_fast_matches_reference_quality_on_random_instances():
    rng = np.random.default_rng(7)
    for _ in range(10):
        A = (rng.random((40, 30)) < 0.15).astype(float)
        for i in range(40):
            if A[i].sum() < 2:
                A[i, rng.choice(30, 2, replace=False)] = 1.0
        x = _lp(A, rng.uniform(1, 10, 30))
        h, f = separate_heuristic(A, x), separate_fast(A, x)
        assert bool(h) == bool(f)
        if h:
            assert f[0][3] >= 0.5 * h[0][3]
