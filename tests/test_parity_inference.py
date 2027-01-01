"""Check inference bounds by enumeration and cut validity on all binary covers."""

from itertools import product

import pytest

pytest.importorskip("highspy")
from tools.parity_inference import np, separate


def test_max_violation_bracket():
    rng = np.random.default_rng(44)
    for _ in range(12):
        A = rng.integers(0, 2, (4, 4))
        A[:, 0] = 1
        x = rng.uniform(0.51, 0.99, 4)
        x[0] = 1
        X = np.array(list(product([0, 1], repeat=4)))
        valid = X[(X @ A.T >= 1).all(axis=1)]
        for level in range(2):
            rhs = np.ones(len(A), dtype=int)
            if level:
                A = np.vstack([A, A[0] + A[1]])
                rhs = np.r_[rhs, 2]
            pool, upper = separate(A, x, rhs)
            for a, b, *_ in pool:
                assert (valid @ a >= b).all()
            U = np.array(list(product([0, 1], repeat=len(A))))
            W = (U @ A)[:, None, :] - X
            H = (U @ rhs)[:, None] - X.sum(axis=1)
            exact = (((H + 1) // 2) - ((W + 1) // 2) @ x).max()
            assert max([0] + [c[2] for c in pool]) <= exact + 1e-9
            assert exact <= upper + 1e-9


def test_triangle():
    A = 1 - np.eye(3, dtype=int)
    pool, upper = separate(A, np.full(3, 0.5))
    assert max(c[2] for c in pool) == upper == 0.5


def test_price_proof():
    from tools.cover_inference import proof

    rng = np.random.default_rng(123)
    X = np.array(list(product([0, 1], repeat=8)))
    for _ in range(50):
        A = rng.integers(0, 2, (5, 8))
        A[:, 0] = 1
        p = rng.integers(0, 12, 5)
        r = rng.integers(0, 12, 8)
        valid = X[(X @ A.T >= 1).all(axis=1)]
        w, h = proof(A, p, r)
        assert h == min(valid @ (p @ A + r)) and h >= sum(p)
        assert min(valid @ w) >= h
    w, h = proof(
        1 - np.eye(3, dtype=int), np.ones(3, dtype=int), np.zeros(3, dtype=int)
    )
    assert h == 4 and (w == 2).all()
