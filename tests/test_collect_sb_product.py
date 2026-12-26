"""Small, exactly solvable product-SB search and training format checks."""
import numpy as np
import pytest
import torch

from bnb_wm.data.datasets import RawSequenceDataset, TransitionDataset
from tools import collect_sb_product as collector


@pytest.fixture
def triangles():
    # Two independent fractional triangles. Covering a triangle needs two
    # vertices, while its relaxation uses three halves. The second costs twice
    # as much, so its product score is 1, vs 0.25 on the first.
    A = np.kron(np.eye(2), np.ones((3, 3)) - np.eye(3))
    return A, np.ones(6), np.repeat([1., 2.], 3)


def test_product_trajectory(tmp_path, monkeypatch, triangles):
    monkeypatch.setattr(collector, "instance", lambda *args: triangles)
    job = ("easy", 1000, 0, tmp_path, 30, None, 3)
    with torch.random.fork_rng(devices=[]):
        result = collector.collect(job)
    assert result["checked"] == 3 and result["max_logit_error"] <= 1e-5
    path = tmp_path / "traj_easy_1000_0.npz"
    with np.load(path, allow_pickle=True) as f:
        data = {k: f[k] for k in f.files}
    assert {"var_features", "con_features", "edge_indices", "edge_values",
            "action_sets", "sb_scores", "sb_gains", "branching_vars", "branch_dirs",
            "local_branching_label", "node_ids", "parent_ids", "depths", "dual_bounds",
            "norm_dual_bounds", "primal_bound", "root_bound", "optimal_valid",
            "next_is_leaf", "subtree_size", "n_steps"} <= data.keys()
    assert data["n_steps"] == 3 and data["optimal_valid"]
    assert data["root_bound"] == 4.5 and data["primal_bound"] == 6.
    np.testing.assert_allclose(data["dual_bounds"], [4.5, 5.5, 5.5])
    np.testing.assert_allclose(data["norm_dual_bounds"], [0, 2/3, 2/3])
    np.testing.assert_allclose(data["sb_scores"][0], [.25] * 3 + [1.] * 3)
    np.testing.assert_array_equal(data["branch_dirs"], [0, -1, 1])
    np.testing.assert_array_equal(data["parent_ids"], [-1, 0, 0])
    np.testing.assert_array_equal(data["next_is_leaf"], [0, 1, 1])
    np.testing.assert_array_equal(data["subtree_size"], [3, 1, 1])
    assert data["probe_count"] == 24
    ds = TransitionDataset([path])
    assert len(ds) == 3
    for i in range(len(ds)):
        graph, meta = ds[i]
        assert graph.x.shape == (12, 19)
        assert data["con_features"][i].shape == (6, 5)
        js = data["action_sets"][i]
        np.testing.assert_array_equal(js, np.where(data["var_features"][i][:, 14] > 1e-4)[0])
        scores = data["sb_scores"][i]
        np.testing.assert_allclose(scores, np.maximum(data["sb_gains"][i], 1e-6).prod(1))
        k = scores.argmax()
        assert k == meta["local_label"] == data["local_branching_label"][i]
        assert js[k] == data["branching_vars"][i]
    paths = RawSequenceDataset([path])
    assert len(paths) == 2
    assert sorted(tuple(p["dir_seq"].tolist()) for p in paths) == [(0., -1.), (0., 1.)]
    assert collector.collect(job)["skipped"]
    with pytest.raises(ValueError, match="Incompatible"):
        collector.collect((*job[:4], 1, None, 0))


def test_incomplete_search(triangles, monkeypatch):
    data, _, _ = collector.search(*triangles, max_nodes=1)
    assert data["n_steps"] == 1 and not data["optimal_valid"]
    assert data["stop_reason"] == "node_limit"
    original = collector.label

    def interrupt(lp, lo, hi, node, cutoff):
        if lp.lp_count:
            raise TimeoutError
        return original(lp, lo, hi, node, cutoff)

    monkeypatch.setattr(collector, "label", interrupt)
    data, _, _ = collector.search(*triangles, max_nodes=30)
    assert data["stop_reason"] == "time_limit" and not data["optimal_valid"]
    assert data["n_steps"] == 1


def test_best_bound_order(triangles):
    A, b, c = triangles
    # An asymmetric cost makes the up child cheaper than the down child.
    c[3] = 1.5
    data, _, _ = collector.search(A, b, c, max_nodes=30)
    assert data["optimal_valid"] and data["primal_bound"] == 5.5
    np.testing.assert_array_equal(data["branch_dirs"], [0, 1, -1])
    np.testing.assert_allclose(data["dual_bounds"], [4.25, 5., 5.5])
    np.testing.assert_allclose(data["sb_gains"][0][3], [1.25, .75])


def test_incomplete_first_probe_never_publishes(tmp_path, monkeypatch, triangles):
    from bnb_wm.solver.lp_backend import LPBackend, LPResult

    monkeypatch.setattr(collector, "instance", lambda *args: triangles)
    original = LPBackend.solve

    def timeout_on_fix(self, lo, hi, *args, **kwargs):
        if np.any(lo == hi):
            return LPResult(False, status="time_limit")
        return original(self, lo, hi, *args, **kwargs)

    monkeypatch.setattr(LPBackend, "solve", timeout_on_fix)
    with pytest.raises(TimeoutError, match="before the first complete label"):
        collector.collect(("easy", 1000, 0, tmp_path, 3, 10., 0))
    assert not list(tmp_path.iterdir())
