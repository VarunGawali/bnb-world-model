"""Re-score the 99 saved real-child parents with work aggregated in linear units.

The size (S) and cost-to-go (C) heads regress log1p(node count). The original
real-child score summed those log predictions over the two children, which
ranks a candidate by the log of a *product* of child sizes. This replay keeps
every saved input (instances, parents, shortlists, MF work labels) and only
changes how the per-child head outputs are combined:

    log sum   :  S(left) + S(right)                      (original aggregation)
    linear    :  1 + expm1(S(left)) + expm1(S(right))    (expected-work units)
    lin+cal   :  as linear, after a per-child calibration of log1p(true count)
                 on the head output, fitted leave-one-instance-out, with a
                 heteroscedastic lognormal correction exp(mu + sigma(mu)^2 / 2)

Lower predicted work wins. No retraining, no solver/config change.

    PYTHONPATH=. python tools/linear_work_rescore.py           # replay (needs highspy, torch)
    PYTHONPATH=. python tools/linear_work_rescore.py --analyse # re-analyse saved replay only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SOURCE = Path("results/real_child/easy_scoring_variants.json")
OUT_DIR = Path("results/linear_rescore")
REPLAY = OUT_DIR / "easy_child_heads.json"
GAMMA_DEFAULT = None  # read from SolverConfig at replay time


# ----------------------------------------------------------------- replay
def replay(data):
    import highspy
    import torch
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.lp_backend import LPBackend
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    from tools.lookahead_scoring import sampled_parents
    from tools.real_child_check import EPS, child_score, load_model, subtree_nodes
    from tools.run_benchmark import instance

    args = data["args"]
    ckpts = args["checkpoints"]
    stems = [Path(p).stem for p in ckpts]
    labels = [f"{Path(p).parent.name}/{Path(p).stem}" if stems.count(Path(p).stem) > 1
              else Path(p).stem for p in ckpts]
    models = {lab: load_model(p) for lab, p in zip(labels, ckpts)}
    cfg = SolverConfig(branch_mode="rollout", mf_blend_alpha=0.2, lookahead_k=args["k"],
                       lookahead_depth=1, size_weight=1.0, ctg_weight=0.0,
                       use_reward_return=True, cut_mode="none")
    rng = np.random.default_rng(args["seed"])
    rows = iter(data["rows"])
    out = []
    for info in data["instances"]:
        seed, idx = info["seed"], info["idx"]
        A, b, c = instance(args["tier"], seed, idx)
        solvers = {}
        for lab, m in models.items():
            s = NeuralBnBSolver(m, torch.device("cpu"), cfg)
            s._A, s._b, s._c = A, b, c
            s._m0, s._n = A.shape
            s._reset_instance_state()
            s._lp_init()
            solvers[lab] = s
        ref = solvers[labels[0]]
        lp_out = LPBackend(highspy, A, b, c)
        for lb, ub, depth, parent in sampled_parents(ref, info["opt"], args, rng):
            row = next(rows)
            assert (seed, idx, depth) == (row["seed"], row["idx"], row["depth"]), "parent order"
            assert abs(parent.obj - row["parent_lp"]) < 1e-6, "parent LP"
            child = {}
            counts = []
            for v, w_exp in zip(row["cands"], row["work"]):
                tot, cc = 0, []
                for val in (0.0, 1.0):
                    l2, u2 = lb.copy(), ub.copy()
                    if val == 0.0:
                        u2[v] = 0.0
                    else:
                        l2[v] = 1.0
                    cr = lp_out.solve(l2, u2, parent.basis)
                    child[(v, val)] = (l2, u2, cr)
                    if not cr.feasible:
                        cc.append(0)
                        continue
                    n_, cen = subtree_nodes(lp_out, l2, u2, info["opt"], args["node_cap"], cr.basis)
                    assert not cen
                    cc.append(n_)
                    tot += n_
                assert tot == w_exp, f"work mismatch {tot} vs {w_exp}"
                counts.append(cc)
            rec = {"seed": seed, "idx": idx, "depth": depth, "work": row["work"],
                   "child_counts": counts, "heads": {}}
            for lab, s in solvers.items():
                m = models[lab]
                h = {k: [] for k in ("S", "C", "V", "r", "feasible", "real")}
                with torch.no_grad():
                    for v in row["cands"]:
                        for k in ("S", "C", "V", "r", "feasible"):
                            h[k].append([])
                        real = 0.0
                        for val in (0.0, 1.0):
                            l2, u2, cr = child[(v, val)]
                            if not cr.feasible:
                                for k in ("S", "C", "V", "r"):
                                    h[k][-1].append(None)
                                h["feasible"][-1].append(False)
                                real += args["closed_bonus"]
                                continue
                            hc, zc = s._encode(cr.sol, l2, u2)
                            fm = torch.as_tensor(np.abs(cr.x - np.round(cr.x)) > 1e-4)
                            fm_ = fm if bool(fm.any()) else None
                            bv = torch.zeros(hc.size(0), dtype=torch.long)
                            h["S"][-1].append(float(m.subtree_size_pred(zc, hc, bv, frac_mask=fm_).reshape(-1)[0]))
                            h["C"][-1].append(float(m.cost_to_go_pred(zc, hc, bv, frac_mask=fm_).reshape(-1)[0]))
                            h["V"][-1].append(float(m.value_pred(zc, hc, bv, frac_mask=fm_).reshape(-1)[0]))
                            h["r"][-1].append(float(m.dynamics_reward_pred(zc).reshape(-1)[0]))
                            h["feasible"][-1].append(True)
                            real += child_score(m, zc, hc, fm, cfg.lookahead_gamma, 1.0)
                        h["real"].append(real)
                saved = np.asarray(row["scores"][lab]["real"])
                h["real_max_abs_diff_vs_saved"] = float(np.max(np.abs(np.asarray(h["real"]) - saved)))
                rec["heads"][lab] = h
            out.append(rec)
            print(f"seed {seed} inst {idx} depth {depth}: ok", flush=True)
    assert next(rows, None) is None, "missing parents"
    return {"gamma": cfg.lookahead_gamma, "closed_bonus": args["closed_bonus"], "rows": out}


# ----------------------------------------------------------------- analysis
def first_argmax(x):
    return int(np.argmax(x))


def calibrate_loio(pred, true, inst):
    """Per-child calibration of log1p(true) on the log head output, fitted
    leave-one-instance-out. Returns (mu, sigma2) per child: linear mean model
    and a linear model for squared residuals (floored at 0)."""
    y = np.log1p(true)
    mu = np.empty_like(pred)
    s2 = np.empty_like(pred)
    for g in np.unique(inst):
        tr, te = inst != g, inst == g
        X = np.c_[np.ones(tr.sum()), pred[tr]]
        beta, *_ = np.linalg.lstsq(X, y[tr], rcond=None)
        res2 = (y[tr] - X @ beta) ** 2
        gam, *_ = np.linalg.lstsq(np.c_[np.ones(tr.sum()), X @ beta], res2, rcond=None)
        mu[te] = beta[0] + beta[1] * pred[te]
        s2[te] = np.maximum(gam[0] + gam[1] * mu[te], 0.0)
    return mu, s2


def analyse(rep, policy_regret_ref, src_rows):
    rows = rep["rows"]
    n, k = len(rows), len(rows[0]["work"])
    work = np.array([r["work"] for r in rows], float)
    inst = np.array([r["seed"] * 1000 + r["idx"] for r in rows])
    best = work.min(axis=1)
    labels = list(rows[0]["heads"])
    results, checks = {}, {}

    def regret_of(score, minimise):
        picks = [int(np.argmin(s)) if minimise else int(np.argmax(s)) for s in score]
        return work[np.arange(n), picks] - best

    # policy + original composites straight from the saved file
    for lab in labels:
        sv = [r["scores"][lab] for r in src_rows]
        results[f"{lab}:policy"] = regret_of(np.array([s["policy"] for s in sv]), False)
        results[f"{lab}:imagined"] = regret_of(np.array([s["imagined"] for s in sv]), False)
        results[f"{lab}:real (saved)"] = regret_of(np.array([s["real"] for s in sv]), False)
    results["mf"] = regret_of(np.array([r["mf"] for r in src_rows]), False)
    results["sb (oracle LP gains)"] = regret_of(np.array([r["sb"] for r in src_rows]), False)

    true_child = np.array([r["child_counts"] for r in rows], float)  # [n,k,2]
    feas = None
    for lab in labels:
        H = [r["heads"][lab] for r in rows]
        checks[lab] = max(h["real_max_abs_diff_vs_saved"] for h in H)
        feas = np.array([h["feasible"] for h in H], bool)
        results[f"{lab}:real (replayed)"] = regret_of(np.array([h["real"] for h in H]), False)
        for head in ("S", "C"):
            P = np.array([[[np.nan if x is None else x for x in c] for c in h[head]] for h in H])
            Pz = np.where(feas, P, 0.0)
            # closed (infeasible) child: zero work, zero log work
            logsum = Pz.sum(axis=2)
            lin = 1 + np.where(feas, np.expm1(Pz), 0.0).sum(axis=2)
            results[f"{lab}:{head} log-sum"] = regret_of(logsum, True)
            results[f"{lab}:{head} linear"] = regret_of(lin, True)
            # calibration on feasible children (instance-held-out)
            m = feas.reshape(-1)
            p_f, t_f = Pz.reshape(-1)[m], true_child.reshape(-1)[m]
            i_f = np.repeat(inst, 2 * k)[m]
            mu, s2 = calibrate_loio(p_f, t_f, i_f)
            mu_full = np.zeros(n * k * 2); s2_full = np.zeros(n * k * 2)
            mu_full[m], s2_full[m] = mu, s2
            mu_full, s2_full = mu_full.reshape(n, k, 2), s2_full.reshape(n, k, 2)
            cal = 1 + np.where(feas, np.expm1(mu_full), 0.0).sum(axis=2)
            cal_v = 1 + np.where(feas, np.exp(mu_full + s2_full / 2) - 1, 0.0).sum(axis=2)
            results[f"{lab}:{head} linear+cal"] = regret_of(cal, True)
            results[f"{lab}:{head} linear+cal+var"] = regret_of(cal_v, True)
            # head quality diagnostics (feasible children)
            lt = np.log1p(t_f)
            checks[f"{lab}:{head} child corr(pred, log1p true)"] = float(np.corrcoef(p_f, lt)[0, 1])
            checks[f"{lab}:{head} child mean(pred - log1p true)"] = float(np.mean(p_f - lt))
            # within-parent rank quality of candidate totals
            rho = []
            for i in range(n):
                if np.ptp(work[i]) and np.ptp(lin[i]):
                    from scipy.stats import spearmanr
                    rho.append(spearmanr(lin[i], work[i])[0])
            checks[f"{lab}:{head} linear within-parent spearman vs work"] = float(np.mean(rho))
    checks["infeasible children"] = int((~feas).sum())
    # ceiling of the log-vs-linear bug: aggregate the TRUE child counts both ways
    results["oracle true counts, log-sum"] = regret_of(np.log1p(true_child).sum(axis=2), True)
    results["oracle true counts, linear"] = regret_of(true_child.sum(axis=2), True)
    # within-parent signal: child prediction vs log1p(true), after removing the
    # parent mean per fixing direction (i.e. comparing candidates' children)
    lt = np.log1p(true_child)
    for lab in labels:
        for head in ("S", "C"):
            P = np.array([r["heads"][lab][head] for r in rows], float)
            a_ = (P - P.mean(axis=1, keepdims=True)).ravel()
            b_ = (lt - lt.mean(axis=1, keepdims=True)).ravel()
            checks[f"{lab}:{head} within-parent child corr (same direction)"] = float(np.corrcoef(a_, b_)[0, 1])

    # summaries with instance-clustered bootstrap
    ref = results["phase4_best:policy"] if "phase4_best:policy" in results else None
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(inst == g) for g in np.unique(inst)]
    B = 10000
    boots = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
             for _ in range(B)]
    summ = {}
    for name, reg in results.items():
        d = reg - ref
        mb = np.array([reg[b].mean() for b in boots])
        db = np.array([d[b].mean() for b in boots])
        summ[name] = {
            "mean_regret": float(reg.mean()),
            "ci95": [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))],
            "diff_vs_policy": float(d.mean()),
            "diff_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
            "wins": int((d < 0).sum()), "losses": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "picks_work_best": float((reg == 0).mean()),
        }
    assert abs(summ["phase4_best:policy"]["mean_regret"] - policy_regret_ref) < 0.01
    return summ, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true", help="skip replay, use saved heads")
    a = ap.parse_args()
    data = json.loads(SOURCE.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not a.analyse:
        import torch
        torch.set_num_threads(2)
        REPLAY.write_text(json.dumps(replay(data)) + "\n")
    rep = json.loads(REPLAY.read_text())
    summ, checks = analyse(rep, 19.94, data["rows"])
    (OUT_DIR / "easy_summary.json").write_text(json.dumps({"summary": summ, "checks": checks},
                                                          indent=1) + "\n")
    lines = [f"{'method':40s} {'regret':>7s} {'95% CI':>15s} {'vs policy':>9s} {'95% CI':>17s}"
             f" {'W':>3s} {'L':>3s} {'T':>3s} {'best':>5s}"]
    for kk, v in summ.items():
        lines.append(f"{kk:40s} {v['mean_regret']:7.2f} [{v['ci95'][0]:5.1f},{v['ci95'][1]:6.1f}]"
                     f" {v['diff_vs_policy']:+9.2f} [{v['diff_ci95'][0]:+6.1f},{v['diff_ci95'][1]:+6.1f}]"
                     f" {v['wins']:3d} {v['losses']:3d} {v['ties']:3d} {100*v['picks_work_best']:4.0f}%")
    lines.append("")
    lines += [f"{kk}: {v}" for kk, v in checks.items()]
    txt = "\n".join(lines)
    (OUT_DIR / "easy_summary.md").write_text(f"```\n{txt}\n```\n")
    print(txt)


if __name__ == "__main__":
    main()
