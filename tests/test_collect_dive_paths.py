"""
collect_dive_paths: every recorded action must match the bound change between
a node and its child (the transition loader reads the PARENT's
branching_vars). Variable features 17/18 carry the node's local lb/ub.
"""

import tempfile
from pathlib import Path

import numpy as np

from tools.collect_dive_paths import BEHAVIOURS, run


def test_actions_match_bound_changes_and_each_dive_has_a_root():
    with tempfile.TemporaryDirectory() as d:
        info = run(("easy", 1400, 0, d, 200))
        z = np.load(Path(d) / "easy" / info["file"], allow_pickle=True)
        ids, par, bv = z["node_ids"], z["parent_ids"], z["branching_vars"]
        vf = z["var_features"]
        pos = {int(n): i for i, n in enumerate(ids)}
        roots = [i for i, p in enumerate(par) if p < 0]
        assert len(roots) == len(BEHAVIOURS)
        checked = 0
        for i, p in enumerate(par):
            if p < 0:
                continue
            pi = pos[int(p)]
            d_lb = np.asarray(vf[i])[:, 17] - np.asarray(vf[pi])[:, 17]
            d_ub = np.asarray(vf[i])[:, 18] - np.asarray(vf[pi])[:, 18]
            changed = np.flatnonzero(d_lb != 0)
            assert changed.tolist() == [int(bv[pi])], (i, changed, bv[pi])
            assert d_lb[bv[pi]] == 1.0 and not d_ub.any()
            assert z["branch_dirs"][i] == 1
            checked += 1
        assert checked > 20
