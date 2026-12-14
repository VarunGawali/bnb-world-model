"""
pair_correction_check.py — cheap CPU check of the residual child-pair scorer
(Codex report 2026-12-12, fix #1) on the 99 saved easy parents.

Score for candidate i at parent p:  s_i = policy_i + w . x_i  (policy frozen)
Loss: within-parent listwise CE against q = B / sum(B), B = strong-branching
product (floored at 1e-6, as in the oracle), + lam * ||w||^2 on standardised
features. 5 folds grouped by instance (4 instances each), regulariser fixed
in advance (main lam = 0.01, sensitivity 0.1).

Feature sets x_i:
  pair     : [u- + u+, |u- - u+|], u^d = [z'-z, h'_i-h_i, r_hat, b_hat - b_parent]
             from the joint-v2 dynamics on both imagined children
  parent   : [z, h_i]  (no dynamics; can the parent state alone do it?)
  shuffled : pair features permuted among the candidates of the same parent
             (child information detached from its candidate)
Reported: mean work regret, within-parent Spearman with SB, share of
policy picks changed, paired difference vs policy with an instance-clustered
bootstrap CI.

    PYTHONPATH=. python tools/pair_correction_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import highspy  # noqa: F401  (LP backend import side effects)
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import rankdata

from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from tools.lookahead_scoring import sampled_parents
from tools.real_child_check import load_model
from tools.run_benchmark import instance

SOURCE = Path("results/real_child/easy_scoring_variants.json")
CKPT = "checkpoints/retrain_v2/joint/phase4_best.pt"
OUT = Path("results/lookahead_scoring/pair_correction.json")
EPS = 1e-6


@torch.no_grad()
def extract(data):
    args = data["args"]
    rng = np.random.default_rng(args["seed"])
    model = load_model(CKPT)
    rows = iter(data["rows"])
    feats = []
    for info in data["instances"]:
        A, b, c = instance(args["tier"], info["seed"], info["idx"])
        s = NeuralBnBSolver(model, torch.device("cpu"), SolverConfig())
        s._A, s._b, s._c = A, b, c
        s._m0, s._n = A.shape
        s._reset_instance_state()
        s._lp_init()
        for lb, ub, depth, parent in sampled_parents(s, info["opt"], args, rng):
            row = next(rows)
            assert (info["seed"], info["idx"], depth) == (row["seed"], row["idx"], row["depth"])
            h, z = s._encode(parent.sol, lb, ub)
            pol = s.model.policy_scores(h, z, torch.zeros(h.size(0), dtype=torch.long))
            base = float(model.dynamics_bound_pred(z).reshape(-1)[0])
            pair, par, pol_s = [], [], []
            for v in row["cands"]:
                zf, hf, _ = model.dynamics_step_full_batched(
                    z.expand(2, -1), h[v].unsqueeze(0).expand(2, -1),
                    h.unsqueeze(0).expand(2, -1, -1), None, torch.tensor([-1.0, 1.0]))
                u = []
                for d in range(2):
                    u.append(torch.cat([zf[d] - z[0], hf[d, v] - h[v],
                                        model.dynamics_reward_pred(zf[d:d + 1]).reshape(1),
                                        (model.dynamics_bound_pred(zf[d:d + 1]) - base).reshape(1)]))
                pair.append(torch.cat([u[0] + u[1], (u[0] - u[1]).abs()]).numpy())
                par.append(torch.cat([z[0], h[v]]).numpy())
                pol_s.append(float(pol[v]))
            # the replayed policy must equal the saved one (same parent state)
            np.testing.assert_allclose(pol_s, row["scores"][Path(CKPT).stem]["policy"], atol=1e-4)
            feats.append({"pair": np.stack(pair), "parent": np.stack(par),
                          "policy": np.asarray(pol_s), "sb": np.asarray(row["sb"]),
                          "work": np.asarray(row["work"], float),
                          "inst": (info["seed"], info["idx"])})
    return feats


def fit(X, P, Q, lam):
    """X [n,k,d], P [n,k] policy, Q [n,k] targets -> w [d]."""
    n, k, d = X.shape

    def f(w):
        s = P + X @ w
        s = s - s.max(1, keepdims=True)
        lsm = s - np.log(np.exp(s).sum(1, keepdims=True))
        loss = -(Q * lsm).sum(1).mean() + lam * w @ w
        g = ((np.exp(lsm) - Q)[:, :, None] * X).sum(1).mean(0) + 2 * lam * w
        return loss, g

    return minimize(f, np.zeros(d), jac=True, method="L-BFGS-B").x


def evaluate(scores, feats, pol):
    reg, rho, changed = [], [], []
    for s, f, p in zip(scores, feats, pol):
        w = f["work"]
        reg.append(w[int(np.argmax(s))] - w.min())
        changed.append(int(np.argmax(s)) != int(np.argmax(p)))
        if np.ptp(s) and np.ptp(f["sb"]):
            rho.append(np.corrcoef(rankdata(s), rankdata(f["sb"]))[0, 1])
    return np.asarray(reg), float(np.mean(rho)), float(np.mean(changed))


def main():
    torch.set_num_threads(2)
    data = json.loads(SOURCE.read_text())
    feats = extract(data)
    insts = sorted({f["inst"] for f in feats})
    rng = np.random.default_rng(0)
    order = rng.permutation(len(insts))
    fold_of = {insts[i]: j % 5 for j, i in enumerate(order)}
    P = np.stack([f["policy"] for f in feats])
    B = np.stack([np.maximum(f["sb"], EPS) for f in feats])
    Q = B / B.sum(1, keepdims=True)
    perm = [rng.permutation(5) for _ in feats]
    sets = {"pair": np.stack([f["pair"] for f in feats]),
            "parent": np.stack([f["parent"] for f in feats])}
    sets["shuffled"] = np.stack([x[p] for x, p in zip(sets["pair"], perm)])
    pol_reg, pol_rho, _ = evaluate(P, feats, P)
    res = {"parents": len(feats), "instances": len(insts), "policy": {
        "regret": float(pol_reg.mean()), "rho_sb": pol_rho}, "runs": {}}
    inst_idx = np.array([insts.index(f["inst"]) for f in feats])
    lines = [f"{len(feats)} parents / {len(insts)} instances; policy regret "
             f"{pol_reg.mean():.2f}, rho_sb {pol_rho:+.3f}",
             f"{'features':10s} {'lam':>5s} {'regret':>7s} {'vs policy [95% CI, inst. bootstrap]':>38s} "
             f"{'rho_sb':>7s} {'changed':>8s}"]
    for name, X in sets.items():
        for lam in (0.01, 0.1):
            S = np.zeros_like(P)
            for k in range(5):
                tr = np.array([fold_of[f["inst"]] != k for f in feats])
                mu, sd = X[tr].reshape(-1, X.shape[2]).mean(0), X[tr].reshape(-1, X.shape[2]).std(0) + 1e-8
                Xs = (X - mu) / sd
                w = fit(Xs[tr], P[tr], Q[tr], lam)
                S[~tr] = P[~tr] + Xs[~tr] @ w
            reg, rho, ch = evaluate(S, feats, P)
            diff = reg - pol_reg
            bs = []
            for _ in range(4000):
                pick = rng.integers(0, len(insts), len(insts))
                m = np.concatenate([np.flatnonzero(inst_idx == i) for i in pick])
                bs.append(diff[m].mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res["runs"][f"{name}_lam{lam}"] = {"regret": float(reg.mean()), "diff": float(diff.mean()),
                                              "ci": [float(lo), float(hi)], "rho_sb": rho, "changed": ch}
            lines.append(f"{name:10s} {lam:5.2f} {reg.mean():7.2f} {diff.mean():+8.2f} [{lo:+6.2f}, {hi:+6.2f}]"
                         f"{'':16s} {rho:+7.3f} {ch:8.0%}")
    s = "\n".join(lines)
    print(s)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    OUT.with_suffix(".md").write_text(f"```\n{s}\n```\n")


if __name__ == "__main__":
    main()
