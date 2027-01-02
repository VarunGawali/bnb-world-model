"""Build the optional backend with sh tools/build_dp.sh before running."""

from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip("tools._dp_kernel")
from tools import dp_policy as dp
from tools.dp_speed import fixture


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("mode", ["ties", "no_prices", "varied"])
def test_native_dp(k, mode):
    rng = np.random.default_rng(981)
    P = fixture(rng)
    m, n = 50, 100
    A = (rng.random((m, n)) < 0.1).astype(float)
    b = np.ones(m)
    y = rng.random(m)
    if mode == "no_prices":
        y.fill(0.0)
    # Include ties at the partition boundary, inactive and fixed columns.
    cost = A.T @ y.astype(np.float32) + (1 if mode == "ties" else rng.normal(size=n))
    C = dp._cache(A, b, cost, P, "verify")
    node = SimpleNamespace(var_lb=np.zeros(n), var_ub=np.ones(n))
    for i in range(8):
        node.var_ub[75:] = 0
        x = rng.random(n) * node.var_ub
        x[15:65] = 0
        sol = dict(x=x, y=y, rc=cost - A.T @ y, slack=A @ x)
        top = rng.choice(15, k, replace=False)
        diag = {}
        dp._predict(
            C, cost, P, sol, node, top, rng.normal(size=(k, 277)), "verify", diag
        )
        assert diag["rerank_max_error"] < 1e-9
    with pytest.raises(ValueError):
        C["entities"].run(x, y, node.var_lb, node.var_ub, [1, n])


def test_weighted_matrix_rejected():
    rng = np.random.default_rng(90)
    with pytest.raises(ValueError, match="binary"):
        dp._cache(
            np.full((12, 80), 2.0), np.ones(12), np.ones(80), fixture(rng), "native"
        )


def test_solver_entrypoint(monkeypatch):
    rng = np.random.default_rng(71)
    P = fixture(rng)
    monkeypatch.setattr(dp, "load", lambda: P)
    A = (rng.random((50, 100)) < 0.2).astype(float)
    y = rng.random(50)
    cost = rng.random(100)
    node = SimpleNamespace(var_lb=np.zeros(100), var_ub=np.ones(100))
    F = np.array([22, 14, 9, 53, 1])
    scores = np.array([1.0, 2.0, 1.0, 3.0, 1.0])
    hold = dict(scores=scores, X=rng.normal(size=(5, 277)).astype(np.float32))

    class Scores:
        def __getitem__(self, idx):
            np.testing.assert_array_equal(idx, F)
            return SimpleNamespace(numpy=lambda: scores)

    arms = {
        key: SimpleNamespace(
            _A=A, _b=np.ones(50), _c=cost, _last_policy_scores=Scores(), _diag={}
        )
        for key in ("reference", "native", "verify")
    }
    for _ in range(4):
        x = rng.random(100)
        lp = SimpleNamespace(sol=dict(x=x, y=y, rc=cost - A.T @ y, slack=A @ x))
        assert (
            len(
                {
                    dp.rerank(state, node, lp, F, 53, hold, key)
                    for key, state in arms.items()
                }
            )
            == 1
        )
    assert arms["verify"]._diag["rerank_nodes"] == 4


def test_direction_shadow_never_changes_choice():
    # Challenger has higher m but one side is at the floor.
    P = fixture(np.random.default_rng(10))
    W = P["sd"]
    for key in ("body.0", "body.2", "head"):
        W[key + ".weight"].fill(0)
        W[key + ".bias"].fill(0)
        W[key + ".weight"][0, 0] = 1
    W["head.weight"][1, 0] = 100
    inp = np.zeros((2, 455))
    inp[1, 0] = 0.1
    audit = {}
    g = dp._head(P, inp, audit)
    np.testing.assert_array_equal(g, dp._head(P, inp))
    assert dp._choice(P, g) == 0
    assert audit["rerank_asym_flips"] == 1
