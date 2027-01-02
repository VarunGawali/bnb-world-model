import numpy as np
import pytest

highspy = pytest.importorskip("highspy")
from bnb_wm.solver.lp_backend import LPBackend, LPResult
from tools import dive_baselines as dives
from tools.run_benchmark import instance


def test_repair_respects_both_locks_and_removes_expensive_redundancy():
    A = np.array([[1., 1., 1., 0.], [0., 0., 0., 1.]])
    c = np.array([3., 1., 4., 2.])
    lo, hi = np.array([1., 0., 0., 0.]), np.array([1., 0., 1., 1.])
    y = dives.repair(A, c, np.array([0., 1., 1., 0.]), lo, hi)
    np.testing.assert_array_equal(y, [1., 0., 0., 1.])
    with pytest.raises(ValueError, match="uncoverable"):
        dives.repair(A, c, y, lo, np.array([1., 0., 1., 0.]))


def test_last_covering_column_forced_up_inside_stale_block():
    A = np.ones((1, 2))
    lo, hi = np.zeros(2), np.ones(2)
    assert dives.fix_block(A, np.array([0.4, 0.4]), lo, hi, 2) == 2
    np.testing.assert_array_equal(lo, [0, 1])
    np.testing.assert_array_equal(hi, [0, 1])


def test_directed_refresh_includes_root_and_partial_last_block():
    A, b, c = instance("easy", 0, 0)
    costs = []
    for k, solves in [(1, 6), (4, 3)]:
        x, r = dives.directed_dive(A, c, k, lambda: LPBackend(highspy, A, b, c), 5)
        assert r["lps"] == solves and r["fixes"] == 5
        assert np.all(A @ x >= b)
        assert r["cost"] == pytest.approx(c @ x)
        assert r["cost"] <= r["trace"][0][2]
        costs.append(r["trace"][0][2])
    assert costs[0] == costs[1]


def test_lp_limit_does_not_silently_score_a_partial_dive(monkeypatch):
    A, b, c = instance("easy", 0, 0)
    original = LPBackend.solve

    def fail_at_refresh(self, *args):
        if self.lp_count:
            return LPResult(False, status="time_limit")
        return original(self, *args)

    monkeypatch.setattr(LPBackend, "solve", fail_at_refresh)

    def factory():
        return LPBackend(highspy, A, b, c)

    with pytest.raises(RuntimeError, match="time_limit"):
        dives.directed_dive(A, c, 1, factory, 4)
    with pytest.raises(RuntimeError, match="time_limit"):
        dives.dive(A, b, c, 1, factory)


def test_saved_reference_must_match_instance():
    with pytest.raises(ValueError, match="instance mismatch"):
        dives.run(("easy", 0, 0, [1], 60., ("wrong", 10.), 16))
