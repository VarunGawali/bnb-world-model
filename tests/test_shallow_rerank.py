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
    for mode in ("sb", "tableau", "twostep"):
        s = NeuralBnBSolver(m, torch.device("cpu"), _cfg(shallow_rerank=mode))
        r = s.solve(A, b, c)
        assert r.status == "optimal" and abs(r.objective - opt) < 1e-6, mode
        d = s._diag
        assert d["rerank_nodes"] > 0
        if mode == "tableau":
            assert d.get("spec_lp", 0) == 0
        else:
            assert d["spec_lp"] > 0 and d["spec_lp"] < d["lp_count_total"]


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
