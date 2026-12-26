"""
Branching rules added 2026-12-23:
  * policy-only branching no longer computes unused dynamics history; results
    must be identical to computing it,
  * branch_mode="hybrid": neural policy at depth <= neural_max_depth, PC-0
    pseudocosts (no encoder call) below; still exact,
  * ClassicalBnBSolver(branch_rule="mf") is genuine most-fractional.
"""

import numpy as np
import torch

from bnb_wm.model.world_model import BnBWorldModel
from bnb_wm.solver.classical_bnb import ClassicalBnBSolver
from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from tools.benchmark_solvers import gen_instance


def _inst(seed=3, m=40, n=80):
    return gen_instance(m, n, np.random.default_rng(seed), 0.08)


def _cfg(**kw):
    base = dict(branch_mode="policy", cut_mode="none", node_selection="bound",
                ors_cascade=False, katz_weight=0.0, primal_heuristic=True,
                time_limit=120, node_limit=20000, size_weight=0.0, ctg_weight=0.0)
    base.update(kw)
    return SolverConfig(**base)


def _model():
    torch.manual_seed(0)
    return BnBWorldModel().eval()


def _optimum(A, b, c):
    r = ClassicalBnBSolver(SolverConfig(time_limit=120, node_limit=50000),
                           sb_init=4, eta=4).solve(A, b, c)
    assert r.status == "optimal"
    return r.objective


def test_policy_without_history_is_identical():
    A, b, c = gen_instance(100, 200, np.random.default_rng(2), 0.05)
    m = _model()
    s1 = NeuralBnBSolver(m, torch.device("cpu"), _cfg())
    r1 = s1.solve(A, b, c)
    s2 = NeuralBnBSolver(m, torch.device("cpu"), _cfg())
    s2._needs_history = lambda: True                 # force the old behaviour
    r2 = s2.solve(A, b, c)
    assert r1.status == r2.status == "optimal"
    assert r1.n_nodes == r2.n_nodes
    assert abs(r1.objective - r2.objective) < 1e-9
    assert np.array_equal(r1.solution, r2.solution)


def test_hybrid_is_exact_and_skips_the_encoder_below_depth():
    A, b, c = gen_instance(100, 200, np.random.default_rng(2), 0.05)   # ~75-node tree
    opt = _optimum(A, b, c)
    for d in (0, 2):
        s = NeuralBnBSolver(_model(), torch.device("cpu"),
                            _cfg(branch_mode="hybrid", neural_max_depth=d))
        calls = {"n": 0}
        enc = s._encode

        def counted(*a, **k):
            calls["n"] += 1
            return enc(*a, **k)

        s._encode = counted
        r = s.solve(A, b, c)
        assert r.status == "optimal"
        assert abs(r.objective - opt) < 1e-6
        pc_nodes = s._diag.get("hybrid_pc_nodes", 0)
        assert pc_nodes > 0
        assert calls["n"] <= 2 ** (d + 1)            # at most the nodes above depth d


def test_hybrid_rejects_learned_node_order():
    import pytest
    A, b, c = _inst()
    s = NeuralBnBSolver(_model(), torch.device("cpu"),
                        _cfg(branch_mode="hybrid", node_selection="cost_to_go"))
    with pytest.raises(ValueError):
        s.solve(A, b, c)


def test_classical_mf_is_most_fractional_and_exact():
    A, b, c = _inst(seed=7)
    opt = _optimum(A, b, c)
    s = ClassicalBnBSolver(SolverConfig(time_limit=120, node_limit=50000),
                           sb_init=0, eta=99, branch_rule="mf")
    picks = []
    orig = s._select_branch_var

    def spy(lp, frac_idx, node, global_ub):
        j = orig(lp, frac_idx, node, global_ub)
        f = np.minimum(lp.x[frac_idx] - np.floor(lp.x[frac_idx]),
                       np.ceil(lp.x[frac_idx]) - lp.x[frac_idx])
        picks.append(np.isclose(min(lp.x[j] - np.floor(lp.x[j]),
                                    np.ceil(lp.x[j]) - lp.x[j]), f.max()))
        return j

    s._select_branch_var = spy
    r = s.solve(A, b, c)
    assert r.status == "optimal" and abs(r.objective - opt) < 1e-6
    assert picks and all(picks)


def test_hybrid_updates_pc_from_neural_children_and_counts_calls():
    A, b, c = gen_instance(100, 200, np.random.default_rng(2), 0.05)
    s = NeuralBnBSolver(_model(), torch.device("cpu"),
                        _cfg(branch_mode="hybrid", neural_max_depth=0))
    picks = []
    select = s._select_branch_var

    def record(*args):
        v, tokens = select(*args)
        picks.append(v)
        return v, tokens

    s._select_branch_var = record
    r = s.solve(A, b, c)
    assert len(picks) == 1
    j = picks[0]
    assert s._pc._cnt_up[j] == s._pc._cnt_dn[j] == 1
    assert r.diagnostics["policy_calls_by_depth"] == {0: 1}
    assert r.diagnostics["hybrid_pc_time"] > 0
    t = r.diagnostics["timing"]
    assert r.model_time == t["encode"] + t["branch"]


def test_extreme_policy_scores_still_pick_a_fractional_variable():
    from types import SimpleNamespace
    s = NeuralBnBSolver(_model(), torch.device("cpu"), _cfg())
    s._policy_scores = lambda *args: torch.tensor([0., -20000., -15000.])
    pick, _ = s._select_branch_var(None, None, np.array([0., .1, .4]),
                                  np.array([1, 2]), SimpleNamespace(past_tokens=None), 0.)
    assert pick == 2
