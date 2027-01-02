"""Regression tests for warm-basis installation in LPBackend (bug found 2026-12-29:
setBasis was called with the wrong signature and the error was swallowed, so no
parent basis was ever installed)."""
import logging

import numpy as np
import pytest

hs = pytest.importorskip("highspy")

from bnb_wm.solver.lp_backend import LPBackend


def _set_cover(m=150, n=300, seed=0):
    rng = np.random.default_rng(seed)
    A = (rng.random((m, n)) < 0.05).astype(np.float64)
    for i in range(m):
        if A[i].sum() == 0:
            A[i, rng.integers(n)] = 1.0
    return A, np.ones(m), rng.uniform(1.0, 10.0, n)


def _root(seed=0, **kw):
    A, b, c = _set_cover(seed=seed)
    lp = LPBackend(hs, A, b, c, **kw)
    r = lp.solve(np.zeros(lp.n), np.ones(lp.n))
    frac = np.flatnonzero((r.x > 1e-6) & (r.x < 1 - 1e-6))
    assert len(frac) >= 6
    return A, b, c, lp, r, frac


def _child(n, j, up):
    lb, ub = np.zeros(n), np.ones(n)
    if up:
        lb[j] = 1.0
    else:
        ub[j] = 0.0
    return lb, ub


def test_parent_basis_is_installed():
    A, b, c, lp, root, frac = _root()
    lp._install_basis(root.basis)
    got = lp._model.getBasis()
    assert [int(s) for s in got.col_status] == [int(s) for s in root.basis[0]]
    assert [int(s) for s in got.row_status] == [int(s) for s in root.basis[1]]
    lp.solve(*_child(lp.n, frac[0], True), root.basis)
    assert lp.basis_counts["installed"] == 2 and lp.basis_counts["rejected"] == 0


def test_parent_warm_uses_fewer_iterations_than_cold():
    A, b, c, lp, root, frac = _root()
    cold = LPBackend(hs, A, b, c, basis_mode="cold")
    w = k = 0
    for j in frac[:6]:
        for up in (True, False):
            i0 = lp.lp_iters; lp.solve(*_child(lp.n, j, up), root.basis); w += lp.lp_iters - i0
            i0 = cold.lp_iters; cold.solve(*_child(lp.n, j, up), root.basis); k += cold.lp_iters - i0
    assert w < k


def test_invalid_basis_is_rejected_logged_and_solved_cold(caplog):
    A, b, c, lp, root, frac = _root()
    bad = (list(root.basis[0])[:-1], list(root.basis[1]))          # wrong column count
    with caplog.at_level(logging.WARNING, logger="bnb_wm.solver.lp_backend"):
        r = lp.solve(np.zeros(lp.n), np.ones(lp.n), bad)
    assert lp.basis_counts["rejected"] == 1
    assert any("rejected" in m for m in caplog.messages)
    assert r.feasible and abs(r.obj - root.obj) < 1e-7
    too_many_rows = (list(root.basis[0]), list(root.basis[1]) + [1])
    lp.solve(np.zeros(lp.n), np.ones(lp.n), too_many_rows)
    assert lp.basis_counts["rejected"] == 2


def test_basis_dimensions_after_cuts():
    from bnb_wm.solver.lp_backend import CutRecord
    A, b, c, lp, root, frac = _root()
    # a valid (redundant) cut: row 0 itself
    try:
        cut = CutRecord(lhs=A[0].copy(), rhs=1.0)
    except TypeError:
        pytest.skip("CutRecord signature differs")
    lp.commit_cuts([cut])
    assert lp.n_rows == A.shape[0] + 1
    r = lp.solve(*_child(lp.n, frac[0], True), root.basis)      # basis has m0 rows
    assert lp.basis_counts["installed"] >= 1 and lp.basis_counts["rejected"] == 0
    assert len(r.basis[1]) == lp.n_rows
    ref = LPBackend(hs, A, b, c, basis_mode="cold").solve(*_child(lp.n, frac[0], True))
    assert abs(r.obj - ref.obj) < 1e-7


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_objectives_agree_cold_legacy_parent(seed):
    A, b, c, lp, root, frac = _root(seed)
    others = {m: LPBackend(hs, A, b, c, basis_mode=m) for m in ("cold", "legacy")}
    for o in others.values():
        o.solve(np.zeros(lp.n), np.ones(lp.n))
    for j in frac[:5]:
        for up in (True, False):
            r = lp.solve(*_child(lp.n, j, up), root.basis)
            for o in others.values():
                q = o.solve(*_child(lp.n, j, up), root.basis)
                assert r.status == q.status
                if r.feasible:
                    assert abs(r.obj - q.obj) < 1e-6 * max(1.0, abs(r.obj))
    assert others["legacy"].basis_counts["installed"] == 0
    assert others["cold"].basis_counts["cold"] > 0


def test_infeasible_child_with_warm_basis_is_certified():
    A, b, c, lp, root, frac = _root()
    vub = np.ones(lp.n)
    vub[np.flatnonzero(A[0])] = 0.0
    r = lp.solve(np.zeros(lp.n), vub, root.basis)
    assert not r.feasible and r.status == "infeasible"
    assert lp.basis_counts["installed"] >= 1


def test_time_limit_with_warm_basis_is_not_infeasible():
    A, b, c = _set_cover(m=400, n=800, seed=3)
    lp = LPBackend(hs, A, b, c)
    root = lp.solve(np.zeros(lp.n), np.ones(lp.n))
    cold = LPBackend(hs, A, b, c, basis_mode="cold")
    r = cold.solve(np.zeros(lp.n), np.ones(lp.n), root.basis, time_limit=1e-7)
    assert r.status in ("time_limit", "optimal")
    assert r.status != "infeasible"


def test_isolated_probe_matches_real_child_work():
    """A cleared probe instance warm from the parent basis reproduces the work of the
    persistent solver's real child solve, even after unrelated solves in between."""
    A, b, c, main, root, frac = _root()
    probe = LPBackend(hs, A, b, c)
    same, tot = 0, 0
    for k, j in enumerate(frac[:8]):
        for o in frac[-3:]:                                    # unrelated nodes in between
            main.solve(*_child(main.n, o, False), root.basis)
        for up in (True, False):
            i0 = main.lp_iters; r = main.solve(*_child(main.n, j, up), root.basis); ri = main.lp_iters - i0
            probe._model.clearSolver()
            i0 = probe.lp_iters; p = probe.solve(*_child(main.n, j, up), root.basis); pi = probe.lp_iters - i0
            assert abs(r.obj - p.obj) < 1e-7
            same += ri == pi; tot += 1
    assert same / tot >= 0.8
