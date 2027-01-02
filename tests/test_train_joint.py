"""
Phase 4 (train_joint) after the training-flaw fixes:
  * without a dynamics loader only the heads train (encoder + dynamics frozen),
  * with a raw-sequence loader the encoder trains and L_dyn is applied,
  * Phase 3 honours train_encoder.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bnb_wm.data.datasets import (RawSequenceDataset, TransitionDataset,
                                  make_raw_collate, transition_collate)
from bnb_wm.model.world_model import BnBWorldModel
from bnb_wm.training.trainer import Trainer

N_VARS, N_CONS, N_EDGES = 10, 6, 20
NODE_IDS, PARENT_IDS = [1, 2, 3, 4, 5], [0, 1, 1, 2, 2]


def _write(path, seed):
    rng = np.random.default_rng(seed)
    T = len(NODE_IDS)
    np.savez_compressed(
        path, n_steps=np.int64(T),
        var_features=rng.standard_normal((T, N_VARS, 19)).astype(np.float32),
        con_features=rng.standard_normal((T, N_CONS, 5)).astype(np.float32),
        edge_indices=np.stack([np.vstack([rng.integers(0, N_CONS, N_EDGES),
                                          rng.integers(0, N_VARS, N_EDGES)]).astype(np.int64)
                               for _ in range(T)]),
        edge_values=rng.standard_normal((T, N_EDGES)).astype(np.float32),
        action_sets=np.array([rng.choice(N_VARS, 4, replace=False) for _ in range(T)], dtype=object),
        local_branching_label=np.zeros(T, dtype=np.int64),
        next_is_leaf=np.zeros(T, dtype=np.int8), depths=np.array([0, 1, 1, 2, 2]),
        branching_vars=np.array([3, 7, 1, 0, 5], dtype=np.int64),
        node_ids=np.array(NODE_IDS, dtype=np.int64), parent_ids=np.array(PARENT_IDS, dtype=np.int64),
        branch_dirs=np.array([0, 1, -1, 1, -1], dtype=np.int8),
        dual_bounds=np.array([10.0, 11.0, 12.5, 11.5, 14.0]),
        root_bound=np.float64(10.0), primal_bound=np.float64(15.0),
        norm_dual_bounds=np.linspace(0, 1, T).astype(np.float32))


def _setup(tmp):
    torch.manual_seed(0)
    files = []
    for s in range(2):
        f = Path(tmp) / f"traj_{s}.npz"
        _write(f, s)
        files.append(f)
    model = BnBWorldModel(hidden_dim=32, n_gnn_layers=1, n_gnn_heads=4,
                          n_dyn_layers=1, n_dyn_heads=4)
    tl = DataLoader(TransitionDataset(files), batch_size=4, collate_fn=transition_collate)
    dl = DataLoader(RawSequenceDataset(files, max_path_len=32), batch_size=2,
                    collate_fn=make_raw_collate())
    return model, tl, dl


def _snap(module):
    return [p.detach().clone() for p in module.parameters()]


def _moved(before, module):
    return any(not torch.equal(a, b) for a, b in zip(before, module.parameters()))


def test_phase4_heads_only_keeps_encoder_and_dynamics_fixed():
    with tempfile.TemporaryDirectory() as tmp:
        model, tl, _ = _setup(tmp)
        enc, dyn, pol = _snap(model.encoder), _snap(model.dynamics), _snap(model.policy)
        Trainer(model, torch.device("cpu"), Path(tmp), amp=False).train_joint(tl, tl, epochs=1)
        assert not _moved(enc, model.encoder)
        assert not _moved(dyn, model.dynamics)
        assert _moved(pol, model.policy)


def test_phase4_with_dynamics_loss_trains_encoder_and_dynamics():
    with tempfile.TemporaryDirectory() as tmp:
        model, tl, dl = _setup(tmp)
        enc, dyn = _snap(model.encoder), _snap(model.dynamics)
        tr = Trainer(model, torch.device("cpu"), Path(tmp), amp=False)
        tr.train_joint(tl, tl, epochs=1, dyn_loader=dl)
        assert _moved(enc, model.encoder)
        assert _moved(dyn, model.dynamics)
        assert len(tr.history["p4_dyn_loss"]) > 0
        assert all(np.isfinite(tr.history["p4_dyn_loss"]))


def test_phase3_train_encoder_flag_is_honoured():
    with tempfile.TemporaryDirectory() as tmp:
        model, _, dl = _setup(tmp)
        enc = _snap(model.encoder)
        Trainer(model, torch.device("cpu"), Path(tmp), amp=False).train_dynamics(
            dl, dl, epochs=1, train_encoder=True)
        assert _moved(enc, model.encoder)


def test_phase4_train_all_without_dynamics_loss_is_the_ablation():
    with tempfile.TemporaryDirectory() as tmp:
        model, tl, _ = _setup(tmp)
        enc, dyn = _snap(model.encoder), _snap(model.dynamics)
        tr = Trainer(model, torch.device("cpu"), Path(tmp), amp=False)
        tr.train_joint(tl, tl, epochs=1, train_all=True)
        assert _moved(enc, model.encoder)          # encoder trains
        assert not _moved(dyn, model.dynamics)     # no dynamics loss -> no gradient
        assert "p4_dyn_loss" not in tr.history
