"""Enumerate all binary covers, including after recursive cut aggregation."""

from itertools import product

import numpy as np
import pytest

pytest.importorskip("highspy")
from tools.intervention_screen import split


def test_split_on_all_integer_covers():
    rng = np.random.default_rng(61)
    X = np.array(list(product([0, 1], repeat=8)))
    for _ in range(40):
        A = rng.integers(0, 2, (5, 8))
        A[:, 0] = 1
        valid = X[(X @ A.T >= 1).all(axis=1)]
        c = rng.uniform(1, 10, 8)
        prior = []
        for j in range(4):
            y = rng.normal(1, 2, (2, len(A) + j))
            w, rhs = split(A, c, j, y, prior)
            assert np.all(valid @ w >= rhs)
            prior.append((w, rhs))


def test_fract_triangle():
    A = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    w, rhs = split(A, np.ones(3), 0, np.array([[1, 1, 0], [0, 0, 1]]))
    assert w.tolist() == [10**6] * 3 and rhs == 2 * 10**6


def test_aggregate_on_odd_cover():
    from tools.intervention_aggregate import best_cuts

    A = np.ones((4, 4)) - np.eye(4)
    count, cuts = best_cuts(A, np.ones(4) / 3, range(4), 3)
    assert count == 1
    w, rhs = cuts[0]
    assert w.tolist() == [1] * 4 and rhs == 2
