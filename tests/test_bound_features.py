"""
Local-bound features (variable columns 17/18 = node lb/ub):
  * models saved before the flag existed keep the old constant 0/1 columns,
  * new models (and the product-SB collector) see the node's fixings,
  * the flag survives a save / load round trip.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from bnb_wm.model.world_model import BnBWorldModel
from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from bnb_wm.training.checkpoint import load_weights_only
from tools.run_benchmark import instance

OLD = "checkpoints/highs_retrain/phase4_final.pt"


class _Capture(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.bound_features = inner.bound_features
        self.x = None

    def forward(self, x, *a, **k):
        self.x = x.clone()
        return self.inner(x, *a, **k)


def _node_features(model):
    A, b, c = instance("easy", 0, 0)
    s = NeuralBnBSolver(model, torch.device("cpu"), SolverConfig())
    s._A, s._b, s._c = A, b, c
    s._m0, s._n = A.shape
    s._reset_instance_state()
    s._lp_init()
    lb, ub = np.zeros(s._n), np.ones(s._n)
    root = s._lp_solve(lb, ub, None)
    frac = np.flatnonzero(np.abs(root.x - root.x.round()) > 1e-4)
    ub[frac[0]] = 0.0                      # fix one variable down
    lb[frac[1]] = 1.0                      # and one up
    r = s._lp_solve(lb, ub, None)
    cap = _Capture(model.encoder)
    model.encoder = cap
    try:
        s._encode(r.sol, lb, ub)
    finally:
        model.encoder = cap.inner
    return cap.x[: s._n].numpy(), lb, ub


def test_old_checkpoint_keeps_constant_bound_columns():
    m = BnBWorldModel()
    load_weights_only(m, OLD, device="cpu")
    assert float(m.encoder.bound_features) == 0.0
    vf, _, _ = _node_features(m.eval())
    assert np.all(vf[:, 17] == 0.0) and np.all(vf[:, 18] == 1.0)


def test_new_model_sees_local_bounds():
    m = BnBWorldModel().eval()
    assert float(m.encoder.bound_features) == 1.0
    vf, lb, ub = _node_features(m)
    np.testing.assert_array_equal(vf[:, 17], lb.astype(np.float32))
    np.testing.assert_array_equal(vf[:, 18], ub.astype(np.float32))
    assert (vf[:, 18] == 0).sum() == 1 and (vf[:, 17] == 1).sum() == 1


def test_flag_survives_save_and_load():
    m = BnBWorldModel()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.pt"
        torch.save({"model": m.state_dict()}, p)
        m2 = BnBWorldModel()
        m2.encoder.bound_features.fill_(0.0)
        load_weights_only(m2, p, device="cpu")
        assert float(m2.encoder.bound_features) == 1.0


def test_collector_records_local_bounds():
    from tools.collect_sb_product import search
    A, b, c = instance("easy", 1000, 0)
    data, _, _ = search(A, b, c, max_nodes=6)
    seen_fixed = False
    for vf in data["var_features"]:
        vf = np.asarray(vf)
        assert set(np.unique(vf[:, 17])) <= {0.0, 1.0}
        assert set(np.unique(vf[:, 18])) <= {0.0, 1.0}
        seen_fixed |= bool((vf[:, 18] == 0).any() or (vf[:, 17] == 1).any())
    assert seen_fixed, "no node below the root recorded a fixing"
