"""Brute-force validity of the exact CG cut construction in tools/cg_headroom.py."""
import itertools

import numpy as np

from tools.cg_headroom import build_cut


def test_cg_cuts_valid_by_enumeration():
    rng = np.random.default_rng(0)
    for trial in range(60):
        m, n = 6, 8
        A = (rng.random((m, n)) < 0.4).astype(np.int64)
        A[np.arange(m), rng.integers(0, n, m)] = 1
        b = np.ones(m, np.int64)
        feas = [np.array(x) for x in itertools.product([0, 1], repeat=n) if (A @ np.array(x) >= b).all()]
        for Q in (2, 3, 5, 1000):
            w = rng.integers(0, Q, m)
            supp = np.flatnonzero(rng.random(n) < 0.5)
            t = rng.integers(0, Q, len(supp))
            al, be = build_cut(A, b, w, t, supp, Q)
            for x in feas:
                assert al @ x >= be, (trial, Q)
