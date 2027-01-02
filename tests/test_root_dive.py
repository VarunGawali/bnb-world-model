"""
Root diving in NeuralBnBSolver: dive covers are checked independently, the
search stays exact, and a (random) learned head loads and runs.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from bnb_wm.model.world_model import BnBWorldModel
from bnb_wm.solver.classical_bnb import ClassicalBnBSolver
from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.dive import DiveHead, is_cover, repair
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from tools.benchmark_solvers import gen_instance


def _inst():
    return gen_instance(100, 200, np.random.default_rng(2), 0.05)


def _cfg(**kw):
    base = dict(branch_mode="hybrid", neural_max_depth=2, cut_mode="none", node_selection="bound",
                ors_cascade=False, katz_weight=0.0, primal_heuristic=True, time_limit=120,
                node_limit=50000, size_weight=0.0, ctg_weight=0.0)
    base.update(kw)
    return SolverConfig(**base)


def test_is_cover_and_repair():
    A, b, c = _inst()
    assert not is_cover(A, b, np.zeros(A.shape[1]))
    assert not is_cover(A, b, np.full(A.shape[1], 0.5))
    x = repair(A, b, c, np.zeros(A.shape[1], bool))
    assert is_cover(A, b, x)


def test_root_dives_keep_the_search_exact():
    A, b, c = _inst()
    opt = ClassicalBnBSolver(SolverConfig(time_limit=120, node_limit=50000),
                             sb_init=4, eta=4).solve(A, b, c).objective
    torch.manual_seed(0)
    m = BnBWorldModel().eval()
    with tempfile.TemporaryDirectory() as d:
        head = Path(d) / "head.pt"
        torch.save(DiveHead().state_dict(), head)
        for mode in ("lp4", "learned"):
            s = NeuralBnBSolver(m, torch.device("cpu"), _cfg(root_dive=mode, dive_head=str(head)))
            r = s.solve(A, b, c)
            assert r.status == "optimal" and abs(r.objective - opt) < 1e-6
            assert s._diag["root_dive_rejected"] == 0
            assert len(s._diag["root_dive_costs"]) == (4 if mode == "lp4" else 1)
            assert min(s._diag["root_dive_costs"]) >= opt - 1e-6


def test_periodic_node_dives_keep_the_search_exact():
    A, b, c = _inst()
    opt = ClassicalBnBSolver(SolverConfig(time_limit=120, node_limit=50000),
                             sb_init=4, eta=4).solve(A, b, c).objective
    torch.manual_seed(0)
    m = BnBWorldModel().eval()
    with tempfile.TemporaryDirectory() as d:
        head = Path(d) / "head.pt"
        torch.save(DiveHead().state_dict(), head)
        for mode in ("lp4", "learned"):
            s = NeuralBnBSolver(m, torch.device("cpu"), _cfg(root_dive=mode, dive_head=str(head),
                                                             dive_every=5, dive_time_frac=1.0))
            r = s.solve(A, b, c)
            assert r.status == "optimal" and abs(r.objective - opt) < 1e-6
            assert s._diag.get("node_dives", 0) > 0
            assert s._diag.get("node_dive_rejected", 0) == 0
