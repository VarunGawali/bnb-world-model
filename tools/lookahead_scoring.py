"""Replay joint-v2 easy shortlists with the original LP solve order. Run from repo root."""
import json
from pathlib import Path

import highspy
import numpy as np
import torch
from scipy.stats import rankdata

from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.lp_backend import LPBackend
from bnb_wm.solver.neural_bnb import NeuralBnBSolver
from tools.real_child_check import EPS, load_model, subtree_nodes
from tools.run_benchmark import instance


SOURCE = Path("results/real_child/easy_scoring_variants.json")
OUTPUT = Path("results/lookahead_scoring/easy.json")
CHECKPOINT = "checkpoints/retrain_v2/joint/phase4_best.pt"


def sampled_parents(solver, opt, args, rng):
    """Follow the same MF dives and RNG consumption as real_child_check.run_instance."""
    parents = []
    for _ in range(args["dives"]):
        lb, ub = np.zeros(solver._n), np.ones(solver._n)
        for depth in range(args["max_depth"] + 1):
            r = solver._lp_solve(lb, ub, None)
            if not r.feasible or r.obj >= opt - EPS:
                break
            frac = np.abs(r.x - np.round(r.x))
            if frac.max() < EPS:
                break
            if depth >= args["min_depth"] and rng.random() < args["keep_prob"]:
                parents.append((lb.copy(), ub.copy(), depth))
            j = int(frac.argmax())
            if rng.random() < 0.5:
                ub[j] = 0
            else:
                lb[j] = 1
    rng.shuffle(parents)
    for lb, ub, depth in parents[:args["parents_per_instance"]]:
        parent = solver._lp_solve(lb, ub, None)
        if np.count_nonzero(np.abs(parent.x - parent.x.round()) > 1e-4) >= 2:
            yield lb, ub, depth, parent


def value(model, z, h, x):
    mask = torch.as_tensor(np.abs(x - x.round()) > 1e-4)
    batch = torch.zeros(len(x), dtype=torch.long)
    return model.value_pred(z, h, batch, frac_mask=mask if mask.any() else None).item()


@torch.no_grad()
def replay(data):
    args = data["args"]
    rng = np.random.default_rng(args["seed"])
    model = load_model(CHECKPOINT)
    rows = iter(data["rows"])
    for info in data["instances"]:
        seed, idx = info["seed"], info["idx"]
        A, b, c = instance(args["tier"], seed, idx)
        solver = NeuralBnBSolver(model, torch.device("cpu"), SolverConfig())
        solver._A, solver._b, solver._c = A, b, c
        solver._m0, solver._n = A.shape
        solver._reset_instance_state()
        solver._lp_init()
        lp = LPBackend(highspy, A, b, c)
        root_lp = LPBackend(highspy, A, b, c)
        root = root_lp.solve(np.zeros(len(c)), np.ones(len(c)), None).obj
        for lb, ub, depth, parent in sampled_parents(solver, info["opt"], args, rng):
            row = next(rows)
            if (seed, idx, depth) != (row["seed"], row["idx"], row["depth"]):
                raise ValueError("Parent sequence differs from saved experiment")
            np.testing.assert_allclose(parent.obj, row["parent_lp"], rtol=0, atol=EPS)
            h, z = solver._encode(parent.sol, lb, ub)
            base = model.dynamics_bound_pred(z).item()
            v0 = value(model, z, h, parent.x)
            out = {k: [] for k in ("lp", "value", "imag", "reward", "real_bound")}
            for var, expected_work in zip(row["cands"], row["work"], strict=True):
                total = 0
                zf, _, _ = model.dynamics_step_full_batched(
                    z.expand(2, -1), h[var].expand(2, -1), h.expand(2, -1, -1),
                    None, torch.tensor([-1., 1.]))
                out["imag"].append((model.dynamics_bound_pred(zf) - base).tolist())
                out["reward"].append(model.dynamics_reward_pred(zf).tolist())
                for key in ("lp", "value", "real_bound"):
                    out[key].append([])
                for direction in (0, 1):
                    lower, upper = lb.copy(), ub.copy()
                    if direction:
                        lower[var] = 1
                    else:
                        upper[var] = 0
                    child = lp.solve(lower, upper, parent.basis)
                    if not child.feasible:
                        raise ValueError(f"Unexpected child LP status: {child.status}")
                    # Intervening solves can change the next LP basis and hence its encoding.
                    count, censored = subtree_nodes(lp, lower, upper, info["opt"],
                                                    args["node_cap"], child.basis)
                    if censored:
                        raise ValueError("Unexpected censored child")
                    total += count
                    hc, zc = solver._encode(child.sol, lower, upper)
                    out["lp"][-1].append(child.obj)
                    out["value"][-1].append(value(model, zc, hc, child.x) - v0)
                    out["real_bound"][-1].append(model.dynamics_bound_pred(zc).item() - base)
                if total != expected_work:
                    raise ValueError(f"Subtree work mismatch: {total} vs {expected_work}")
            out = {k: np.asarray(v) for k, v in out.items()}
            out["gain"] = out["lp"] - parent.obj
            out["progress"] = np.clip((out["lp"] - root) / (info["opt"] - root), 0, 1)
            product = np.maximum(out["gain"], EPS).prod(axis=1)
            np.testing.assert_allclose(product, row["sb"], rtol=1e-5, atol=1e-10)
            yield out
    if next(rows, None) is not None:
        raise ValueError("Missing parents")


def rank_summary(scores, target, work, policy):
    """Average ranks for ties. A constant row has undefined correlation."""
    corrs, regrets, fallback, random_tie = [], [], [], []
    for s, t, w, p in zip(scores, target, work, policy):
        if np.ptp(s) and np.ptp(t):
            corrs.append(np.corrcoef(rankdata(s), rankdata(t))[0, 1])
        tied = np.flatnonzero(s == s.max())
        regrets.append(w[tied[0]] - w.min())
        fallback.append(w[tied[p[tied].argmax()]] - w.min())
        random_tie.append(w[tied].mean() - w.min())
    return dict(valid_rho=len(corrs), rho=float(np.mean(corrs)) if corrs else None,
                constant=int((np.ptp(scores, axis=1) == 0).sum()),
                top_tied=int(((scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()),
                regret=float(np.mean(regrets)), policy_tiebreak=float(np.mean(fallback)),
                uniform_tiebreak=float(np.mean(random_tie)))


def main():
    torch.set_num_threads(2)
    data = json.loads(SOURCE.read_text())
    rows = data["rows"]
    if CHECKPOINT not in data["args"]["checkpoints"] or any(any(r["censored"]) for r in rows):
        raise ValueError("Expected joint-v2 experiment with uncensored work")
    heads = [r["scores"][Path(CHECKPOINT).stem] for r in rows]
    scores = {key: np.array([h[key] for h in heads]) for key in heads[0]}
    work = np.array([r["work"] for r in rows])
    sb = np.array([r["sb"] for r in rows])
    replayed = list(replay(data))
    values = {k: np.stack([r[k] for r in replayed]) for k in replayed[0]}
    result = {"source": str(SOURCE), "checkpoint": CHECKPOINT, "parents": len(rows),
              "instances": len(data["instances"]), "within_parent_variance_fraction": {}}
    for key in ("lp", "progress"):
        y = values[key]
        result["within_parent_variance_fraction"][key] = float(y.var(axis=(1, 2)).mean() / y.var())
    result["all_raw_imag_gains_nonpositive"] = int((values["imag"].max(axis=(1, 2)) <= 0).sum())
    result["raw_imag_constant"] = int((np.ptp(values["imag"], axis=(1, 2)) == 0).sum())
    scores["sb"] = sb
    for key in ("gain", "value", "imag", "reward", "real_bound"):
        gains = values[key]
        scores[key + "_raw_sum"] = gains.sum(axis=2)
        scores[key + "_raw_min"] = gains.min(axis=2)
        scores[key + "_prod"] = np.maximum(gains, EPS).prod(axis=2)
    for new, old in (("imag_prod", "imag_bprod"), ("value_prod", "real_vprod")):
        result[new + "_match"] = int(np.isclose(scores[new], scores[old], rtol=1e-3, atol=1e-10).sum())
    # Variation across candidates with the fixing direction held constant.
    result["within_parent_direction_variance_fraction"] = {}
    for key in ("lp", "progress"):
        y = values[key]
        result["within_parent_direction_variance_fraction"][key] = float(y.var(axis=1).mean() / y.var())
    result["directional_rho"] = {}
    for key in ("imag", "value", "reward", "real_bound"):
        result["directional_rho"][key] = {}
        for direction, label in enumerate(("down", "up")):
            preds = values[key][:, :, direction]
            gains = values["gain"][:, :, direction]
            summary = rank_summary(preds, gains, work, scores["policy"])
            result["directional_rho"][key][label] = {k: summary[k] for k in ("rho", "valid_rho")}
    result["scores"] = {k: rank_summary(v, sb, work, scores["policy"]) for k, v in scores.items()}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
