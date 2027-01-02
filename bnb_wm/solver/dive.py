"""
Primal diving heuristics for Set Cover used inside NeuralBnBSolver.

A dive repeatedly fixes one fractional column to 1 and re-solves the LP,
until the LP is integral or the fixed columns cover every row; an exact
greedy repair (cheapest cost per newly covered row) completes the cover and
redundant columns are dropped (most expensive first). Every returned cover is
checked independently (binary, A x >= b) by the caller before it can become
an incumbent, so a heuristic can never compromise correctness.

  lp_dive       choose the largest LP value (rng None) or uniformly among the
                three largest (randomised restart)
  learned_dive  a scoring head on the solver's own encoder embeddings picks the
                column; real encoding refreshed every `refresh` fixings and
                reused in between (no dynamics model). Head weights:
                tools/imagined_dive.py train_cc (completion-cost ranking).
"""

from __future__ import annotations

import numpy as np
import torch

FRAC = 1e-6


class DiveHead(torch.nn.Module):
    """Same architecture as tools/imagined_dive.Head (weights interchangeable)."""

    def __init__(self, H: int = 128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3 * H, 128), torch.nn.ReLU(),
                                       torch.nn.Linear(128, 1))

    def forward(self, h, z):                      # h [k, H], z [1, H] -> [k]
        zb = z.expand(h.size(0), -1)
        return self.net(torch.cat([h, zb, h * zb], -1)).squeeze(-1)


def repair(A, b, c, chosen):
    x = np.asarray(chosen, bool).copy()
    cov = A @ x
    while (cov < b - 1e-9).any():
        unc = cov < b - 1e-9
        gain = A[unc].sum(0)
        gain[x] = 0
        if gain.max() <= 0:
            return None
        ratio = np.where(gain > 0, c / np.maximum(gain, 1), np.inf)
        j = int(np.argmin(ratio))
        x[j] = True
        cov += A[:, j]
    for j in np.argsort(-c):
        if x[j] and (cov - A[:, j] >= b - 1e-9).all():
            x[j] = False
            cov -= A[:, j]
    return x.astype(np.float64)


def _dive_loop(solver, choose, max_steps=1000, deadline=None, lo0=None, hi0=None):
    import time
    A, b, c = solver._A, solver._b, solver._c
    n = A.shape[1]
    lo = np.zeros(n) if lo0 is None else np.asarray(lo0, float).copy()
    hi = np.ones(n) if hi0 is None else np.asarray(hi0, float).copy()
    basis = None
    for _ in range(max_steps):
        if deadline is not None and time.perf_counter() > deadline:
            break
        r = solver._lp_solve(lo, hi, basis)
        if not r.feasible:
            break
        basis = r.basis
        if ((A @ lo) >= b - 1e-9).all():
            break
        cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
        if len(cand) == 0:
            lo = np.maximum(lo, np.round(r.x))
            break
        lo[choose(r, lo, hi, cand)] = 1.0
    return repair(A, b, c, lo > 0.5)


def lp_dive(solver, rng=None, deadline=None, lo0=None, hi0=None):
    def choose(r, lo, hi, cand):
        order = cand[np.argsort(-r.x[cand], kind="stable")]
        return int(order[0] if rng is None else rng.choice(order[:3]))
    return _dive_loop(solver, choose, deadline=deadline, lo0=lo0, hi0=hi0)


def learned_dive(solver, head, refresh=2, deadline=None, lo0=None, hi0=None):
    state = {"h": None, "z": None, "since": 0}

    @torch.no_grad()
    def choose(r, lo, hi, cand):
        if state["h"] is None or state["since"] >= refresh:
            state["h"], state["z"] = solver._encode(r.sol, lo, hi)
            state["since"] = 0
            solver._diag["dive_encodes"] = solver._diag.get("dive_encodes", 0) + 1
        state["since"] += 1
        idx = torch.as_tensor(cand, dtype=torch.long, device=state["h"].device)
        return int(cand[int(head(state["h"][idx], state["z"]).argmax())])
    return _dive_loop(solver, choose, deadline=deadline, lo0=lo0, hi0=hi0)


def is_cover(A, b, x) -> bool:
    """Independent check: binary and A x >= b."""
    if x is None:
        return False
    x = np.asarray(x, float)
    return bool(np.all((x == 0) | (x == 1)) and np.all(A @ x >= b - 1e-9))
