"""
rescore_linear.py — does aggregating subtree-size predictions in LINEAR work
units (instead of summing log1p predictions, i.e. multiplying sizes) fix the
child scoring? Re-scores the 99 saved easy parents (joint v2) with no
retraining.

The size head S and the cost-to-go head C regress log1p(node count). The
deployed score sums per-child  r + γV − S  over both children, which for the
size term is  −(S⁻ + S⁺) = −log[(1+N⁻)(1+N⁺)]  (a product). The tree backup
for total work is  Q = 1 + N⁻ + N⁺, so the linear-space score is
−(expm1(S⁻) + expm1(S⁺)).  exp of a log-regression is biased low for heavy
tails; a per-parent constant factor cannot change a within-parent ranking
only if it is the same for both children, so we also report a calibrated
variant that rescales each head by its median true/predicted ratio
(leave-one-instance-out, for honesty).

Replays the original LP solve order (tools/lookahead_scoring.py) so child
encodings match the saved experiment; checks SB products and work totals.

    PYTHONPATH=. python tools/rescore_linear.py
"""

from __future__ import annotations

import json
from pathlib import Path

import highspy
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr, wilcoxon

from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.lp_backend import LPBackend
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from tools.lookahead_scoring import CHECKPOINT, SOURCE, sampled_parents
from tools.real_child_check import EPS, load_model, subtree_nodes
from tools.run_benchmark import instance

OUT = Path("results/lookahead_scoring/rescore_linear.json")


def heads(model, z, h, mask):
    b = torch.zeros(h.size(0), dtype=torch.long)
    fm = mask if mask is not None and bool(mask.any()) else None
    return (float(model.subtree_size_pred(z, h, b, frac_mask=fm).reshape(-1)[0]),
            float(model.cost_to_go_pred(z, h, b, frac_mask=fm).reshape(-1)[0]))


@torch.no_grad()
def replay(data):
    args = data["args"]
    rng = np.random.default_rng(args["seed"])
    model = load_model(CHECKPOINT)
    rows = iter(data["rows"])
    out = []
    for info in data["instances"]:
        seed, idx = info["seed"], info["idx"]
        A, b, c = instance(args["tier"], seed, idx)
        solver = NeuralBnBSolver(model, torch.device("cpu"), SolverConfig())
        solver._A, solver._b, solver._c = A, b, c
        solver._m0, solver._n = A.shape
        solver._reset_instance_state()
        solver._lp_init()
        lp = LPBackend(highspy, A, b, c)
        for lb, ub, depth, parent in sampled_parents(solver, info["opt"], args, rng):
            row = next(rows)
            assert (seed, idx, depth) == (row["seed"], row["idx"], row["depth"])
            h, z = solver._encode(parent.sol, lb, ub)
            pmask = torch.as_tensor(np.abs(parent.x - parent.x.round()) > 1e-4)
            rec = {"inst": (seed, idx), "work": np.asarray(row["work"], float),
                   "policy": np.asarray(row["scores"][Path(CHECKPOINT).stem]["policy"]),
                   "sb": np.asarray(row["sb"]), "n_true": [], "S_real": [], "C_real": [],
                   "S_imag": [], "C_imag": []}
            for var, expected in zip(row["cands"], row["work"], strict=True):
                zf, hf, _ = model.dynamics_step_full_batched(
                    z.expand(2, -1), h[var].expand(2, -1), h.expand(2, -1, -1),
                    None, torch.tensor([-1.0, 1.0]))
                cm = pmask.clone()
                cm[var] = False
                si, ci = zip(*[heads(model, zf[d:d + 1], hf[d], cm) for d in range(2)])
                rec["S_imag"].append(si)
                rec["C_imag"].append(ci)
                total, n_true, sr, cr = 0, [], [], []
                for direction in (0, 1):                     # 0 = down (x=0), 1 = up (x=1)
                    lower, upper = lb.copy(), ub.copy()
                    if direction:
                        lower[var] = 1
                    else:
                        upper[var] = 0
                    child = lp.solve(lower, upper, parent.basis)
                    assert child.feasible, child.status
                    cnt, cen = subtree_nodes(lp, lower, upper, info["opt"], args["node_cap"], child.basis)
                    assert not cen
                    total += cnt
                    n_true.append(cnt)
                    hc, zc = solver._encode(child.sol, lower, upper)
                    s, cc = heads(model, zc, hc, torch.as_tensor(np.abs(child.x - child.x.round()) > 1e-4))
                    sr.append(s)
                    cr.append(cc)
                assert total == expected, (total, expected)
                rec["n_true"].append(n_true)
                rec["S_real"].append(sr)
                rec["C_real"].append(cr)
            for k in ("n_true", "S_real", "C_real", "S_imag", "C_imag"):
                rec[k] = np.asarray(rec[k], float)            # [5, 2]
            out.append(rec)
    return out


def regret(scores, recs):
    return np.array([r["work"][int(np.argmax(s))] - r["work"].min() for s, r in zip(scores, recs)])


def rho_work(scores, recs):
    v = [spearmanr(s, -r["work"])[0] for s, r in zip(scores, recs)
         if np.ptp(s) > 0 and np.ptp(r["work"]) > 0]
    return float(np.mean(v)), len(v)


def main():
    torch.set_num_threads(2)
    data = json.loads(SOURCE.read_text())
    recs = replay(data)
    insts = sorted({r["inst"] for r in recs})
    inst_idx = np.array([insts.index(r["inst"]) for r in recs])
    pol = [r["policy"] for r in recs]
    base = regret(pol, recs)
    rng = np.random.default_rng(0)

    # per-child calibration of each head: does it rank children / candidates?
    calib = {}
    for k in ("S_real", "C_real", "S_imag", "C_imag"):
        pred = np.concatenate([r[k].ravel() for r in recs])
        true = np.log1p(np.concatenate([r["n_true"].ravel() for r in recs]))
        within = [spearmanr(r[k].ravel(), r["n_true"].ravel())[0] for r in recs
                  if np.ptp(r[k]) > 0 and np.ptp(r["n_true"]) > 0]
        calib[k] = {"rho_all_children": float(spearmanr(pred, true)[0]),
                    "rho_within_parent": float(np.mean(within)),
                    "mean_pred_log1p": float(pred.mean()), "mean_true_log1p": float(true.mean())}

    def loo_scale(k):
        """per-instance scale factor for expm1(pred) fitted on the other instances (median ratio)."""
        f = {}
        for i in range(len(insts)):
            tr = [r for r, j in zip(recs, inst_idx) if j != i]
            ratio = np.concatenate([(1 + r["n_true"].ravel()) / np.exp(r[k].ravel()) for r in tr])
            f[i] = float(np.median(ratio))
        return f

    variants = {"policy": pol}
    for k in ("S_real", "C_real", "S_imag", "C_imag"):
        variants[f"{k} log-sum (current)"] = [-r[k].sum(1) for r in recs]
        variants[f"{k} linear-sum"] = [-np.expm1(r[k]).sum(1) for r in recs]
        sc = loo_scale(k)
        variants[f"{k} linear-sum calibrated"] = [-(sc[j] * np.exp(r[k]) - 1).sum(1)
                                                  for r, j in zip(recs, inst_idx)]
        variants[f"{k} max-child"] = [-r[k].max(1) for r in recs]
    variants["true work (oracle)"] = [-r["work"] for r in recs]

    res = {"parents": len(recs), "instances": len(insts), "calibration": calib, "variants": {}}
    lines = [f"{len(recs)} easy parents / {len(insts)} instances (joint v2); policy regret {base.mean():.2f}",
             "head calibration vs true per-child log1p(work): rho over all children / within parent",
             *[f"  {k:7s} {v['rho_all_children']:+.3f} / {v['rho_within_parent']:+.3f}   "
               f"(mean pred {v['mean_pred_log1p']:.2f}, true {v['mean_true_log1p']:.2f})"
               for k, v in calib.items()],
             f"{'score':32s} {'regret':>7s} {'vs policy [95% CI]':>24s} {'p':>8s} {'rho(-work)':>11s}"]
    for name, sc in variants.items():
        reg = regret(sc, recs)
        d = reg - base
        bs = []
        for _ in range(4000):
            pick = rng.integers(0, len(insts), len(insts))
            m = np.concatenate([np.flatnonzero(inst_idx == i) for i in pick])
            bs.append(d[m].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = wilcoxon(d).pvalue if np.any(d) else float("nan")
        rw, n = rho_work(sc, recs)
        res["variants"][name] = {"regret": float(reg.mean()), "diff": float(d.mean()),
                                 "ci": [float(lo), float(hi)], "p": float(p), "rho_work": rw, "n_rho": n}
        lines.append(f"{name:32s} {reg.mean():7.2f} {d.mean():+7.2f} [{lo:+6.2f}, {hi:+6.2f}] "
                     f"{p:8.3g} {rw:+8.3f} (n={n})")
    s = "\n".join(lines)
    print(s)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    OUT.with_suffix(".md").write_text(f"```\n{s}\n```\n")


if __name__ == "__main__":
    main()
