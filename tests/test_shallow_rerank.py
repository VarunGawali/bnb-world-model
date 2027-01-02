"""Track B pilot arms: exact search stays exact; speculative LPs are counted;
the tableau estimate is (mostly) a lower bound on the exact child LP gain."""

import numpy as np
import torch

from bnb_wm.model.world_model import BnBWorldModel
from bnb_wm.solver.classical_bnb import ClassicalBnBSolver
from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.neural_bnb import NeuralBnBSolver, Node
from tools.benchmark_solvers import gen_instance


def _cfg(**kw):
    base = dict(branch_mode="hybrid", neural_max_depth=3, cut_mode="none", node_selection="bound",
                ors_cascade=False, katz_weight=0.0, primal_heuristic=True, time_limit=120,
                node_limit=50000, size_weight=0.0, ctg_weight=0.0)
    base.update(kw)
    return SolverConfig(**base)


def test_rerank_arms_exact_and_counted():
    A, b, c = gen_instance(100, 200, np.random.default_rng(3), 0.05)
    opt = ClassicalBnBSolver(SolverConfig(time_limit=120, node_limit=50000), sb_init=4, eta=4).solve(A, b, c).objective
    torch.manual_seed(0)
    m = BnBWorldModel().eval()
    for mode in ("sb", "sbmin", "tableau", "twostep", "twostep_lds", "twostep_rand", "twostep_prod", "rand_top5"):
        s = NeuralBnBSolver(m, torch.device("cpu"), _cfg(shallow_rerank=mode))
        r = s.solve(A, b, c)
        assert r.status == "optimal" and abs(r.objective - opt) < 1e-6, mode
        d = s._diag
        assert d["rerank_nodes"] > 0
        if mode in ("tableau", "rand_top5"):
            assert d.get("spec_lp", 0) == 0
        else:
            assert d["spec_lp"] > 0


def test_tableau_is_mostly_a_lower_estimate():
    A, b, c = gen_instance(100, 200, np.random.default_rng(3), 0.05)
    torch.manual_seed(0)
    s = NeuralBnBSolver(BnBWorldModel().eval(), torch.device("cpu"), _cfg())
    import time
    s._t0 = time.perf_counter()
    s._A, s._b, s._c = (np.ascontiguousarray(v, dtype=np.float64) for v in (A, b, c))
    s._m0, s._n = A.shape
    s._reset_instance_state(); s._lp_init()
    n = A.shape[1]
    lp = s._lp_solve(np.zeros(n), np.ones(n), None)
    frac = np.flatnonzero((lp.x > 1e-4) & (lp.x < 1 - 1e-4))
    assert len(frac) > 0
    node = Node(lb=lp.obj, depth=0, var_lb=np.zeros(n), var_ub=np.ones(n), node_id=0, priority=0.0)
    est = s._tableau_gains(lp, frac, node, 1e6)
    assert est is not None
    ok = tot = 0
    for j, (gu, gd) in zip(frac, est):
        for up, g in ((True, gu), (False, gd)):
            lb, ub = np.zeros(n), np.ones(n)
            (lb if up else ub)[j] = 1.0 if up else 0.0
            r = s._lp_solve(lb, ub, lp.basis)
            exact = (r.obj - lp.obj) if r.feasible else np.inf
            tot += 1; ok += int(g <= exact + 1e-6)
    assert ok / tot >= 0.9, (ok, tot)


def _solve(mode, A, b, c, **kw):
    torch.manual_seed(0)
    s = NeuralBnBSolver(BnBWorldModel().eval(), torch.device("cpu"), _cfg(shallow_rerank=mode, **kw))
    return s, s.solve(A, b, c)


def test_discrepancy_skip_matches_exhaustive():
    """Skipping alternatives that cannot beat the winner must not change any decision."""
    for seed in (3, 7):
        A, b, c = gen_instance(100, 200, np.random.default_rng(seed), 0.05)
        s1, r1 = _solve("twostep_lds", A, b, c)
        s2, r2 = _solve("twostep_lds_full", A, b, c)
        assert abs(r1.objective - r2.objective) < 1e-9 and r1.n_nodes == r2.n_nodes
        assert s1._diag["rerank_changed"] == s2._diag["rerank_changed"]
        assert s1._diag.get("lds_evaluated", 0) <= s2._diag.get("lds_evaluated", 0)


def test_unresolved_probes_fall_back_to_policy():
    """Time-limit / error probes must never be scored as closed branches."""
    A, b, c = gen_instance(100, 200, np.random.default_rng(3), 0.05)
    base, rb = _solve("none", A, b, c)
    torch.manual_seed(0)
    s = NeuralBnBSolver(BnBWorldModel().eval(), torch.device("cpu"), _cfg(shallow_rerank="twostep"))
    from bnb_wm.solver.neural_bnb import _LP
    s._spec_lp_real = s._spec_lp
    s._spec_lp = lambda lb, ub, basis: (_LP(False, status="time_limit"), "unresolved")
    r = s.solve(A, b, c)
    assert r.status == "optimal" and abs(r.objective - rb.objective) < 1e-6
    assert s._diag["rerank_fallback"] == s._diag["rerank_nodes"] and s._diag["rerank_changed"] == 0
    assert r.n_nodes == rb.n_nodes          # identical to the plain policy


def test_spec_lp_respects_time_budget():
    A, b, c = gen_instance(100, 200, np.random.default_rng(3), 0.05)
    torch.manual_seed(0)
    s = NeuralBnBSolver(BnBWorldModel().eval(), torch.device("cpu"), _cfg(shallow_rerank="sb"))
    import time
    s.solve(A, b, c)
    s._t0 = time.perf_counter() - 10 * s.cfg.time_limit      # budget exhausted
    r, st = s._spec_lp(np.zeros(200), np.ones(200), None)
    assert r is None and st == "unresolved"


def test_probes_do_not_change_the_search():
    """Probe-only mode (probes run, policy choice kept) must give the identical tree."""
    for seed in (3, 7):
        A, b, c = gen_instance(100, 200, np.random.default_rng(seed), 0.05)
        _, r0 = _solve("none", A, b, c)
        s1, r1 = _solve("probe_only", A, b, c)
        assert s1._diag.get("spec_lp", 0) > 0
        assert r0.n_nodes == r1.n_nodes and abs(r0.objective - r1.objective) < 1e-9
