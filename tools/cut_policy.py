"""
cut_policy.py — learn, per instance, whether and how much to cut (zero-half).

collect: for every instance compute cheap root features (root LP, two
         zero-half rounds on a scratch LP, a greedy incumbent; timed) and
         solve it under each cut mode in the same classical harness as
         tools/zerohalf_e2e.py. "none_b" repeats "none" to measure how much
         of any oracle gain is timing noise.
learn:   per mode, ridge regression of log(time_mode / time_none) on the
         features (fit on --train seeds); pick the mode with the lowest
         prediction. Also a one-feature threshold rule. Evaluated on the
         --test seeds against every fixed mode, the per-instance oracle and
         the noise-only oracle (none vs none_b). Feature time is charged to
         the learned policies.

    PYTHONPATH=. python tools/cut_policy.py collect --seeds 10 11 ... \
        --out results/cut_policy/easy.jsonl
    PYTHONPATH=. python tools/cut_policy.py learn results/cut_policy/easy.jsonl \
        --train 10 ... --test 0 2 3 ...
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODES = {"none": ("none", 10), "none_b": ("none", 10), "zh_r2": ("zerohalf_root", 2),
         "zh_root": ("zerohalf_root", 10), "zh_tree": ("zerohalf", 10)}
CHOICES = ["none", "zh_r2", "zh_root", "zh_tree"]
FEATS = ["gap_proxy", "frac_share", "mean_frac", "n_cuts1", "max_viol1", "gain1", "gain2",
         "gain2_over_1", "root_lp_time", "log_n_frac"]


def greedy_cover(A, c):
    m, n = A.shape
    covered = np.zeros(m, bool)
    x = np.zeros(n)
    while not covered.all():
        cnt = A[~covered].sum(0)
        ratio = np.where(cnt > 0, c / np.maximum(cnt, 1), np.inf)
        j = int(np.argmin(ratio))
        x[j] = 1
        covered |= A[:, j] > 0
    for j in np.argsort(-c):                       # drop redundant columns
        if x[j] and ((A @ x - A[:, j]) >= 1).all():
            x[j] = 0
    return float(c @ x)


def root_features(A, b, c):
    from tools.zerohalf_rounds import LP
    from bnb_wm.solver.zerohalf import separate_fast
    t0 = time.perf_counter()
    lp = LP(A, b, c)
    z0, x = lp.solve()
    t_lp = time.perf_counter() - t0
    inc = greedy_cover(A, c)
    frac = np.minimum(x, 1 - x)
    isf = frac > 1e-6
    gaps, ncut, mviol = [], 0, 0.0
    z = z0
    for r in range(2):
        cuts = separate_fast(A, x, max_cuts=20)
        if r == 0:
            ncut = len(cuts)
            mviol = float(cuts[0][3]) if cuts else 0.0
        if cuts:
            lp.add([(l, h) for l, h, _, _ in cuts])
            z, x = lp.solve()
        gaps.append(z)
    den = max(inc - z0, 1e-9)
    g1, g2 = (gaps[0] - z0) / den, (gaps[1] - z0) / den
    f = {"gap_proxy": (inc - z0) / max(abs(inc), 1e-9), "frac_share": float(isf.mean()),
         "mean_frac": float(frac[isf].mean()) if isf.any() else 0.0, "n_cuts1": ncut,
         "max_viol1": mviol, "gain1": g1, "gain2": g2,
         "gain2_over_1": (g2 - g1) / max(g1, 1e-6), "root_lp_time": t_lp,
         "log_n_frac": float(np.log1p(isf.sum()))}
    return f, time.perf_counter() - t0


def solve_mode(A, b, c, mode, tl):
    from bnb_wm.solver.classical_bnb import ClassicalBnBSolver
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.lp_backend import incumbent_check
    cm, rounds = MODES[mode]
    cfg = SolverConfig(branch_mode="most_fractional", cut_mode=cm, node_selection="bound",
                       time_limit=tl, node_limit=10 ** 7, cut_budget_cap=200, cut_depth_max=10,
                       cut_rounds=1, zh_rounds_root=rounds, ors_cascade=False, katz_weight=0.0,
                       primal_heuristic=True, primal_heuristic_every=50, trace_every=0)
    t = time.perf_counter()
    r = ClassicalBnBSolver(cfg, sb_init=0, eta=99).solve(A, b, c)
    wall = time.perf_counter() - t
    ok = r.solution is not None and bool(incumbent_check(A, b, r.solution).get("incumbent_feasible"))
    return {"status": r.status, "obj": None if r.solution is None else float(r.objective),
            "nodes": int(r.n_nodes), "wall": wall, "cuts": int(r.cuts_added),
            "gap": float(r.optimality_gap), "feasible": ok}


def run(job):
    from tools.run_benchmark import instance
    tier, seed, idx, tl = job
    A, b, c = instance(tier, seed, idx)
    f, ft = root_features(A, b, c)
    rec = {"tier": tier, "seed": seed, "idx": idx, "features": f, "feat_time": ft, "modes": {}}
    for m in MODES:
        rec["modes"][m] = solve_mode(A, b, c, m, tl)
    return rec


def collect(a):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["idx"]))
    jobs = [(a.tier, s, i, a.time_limit) for s in a.seeds for i in range(a.n_instances)
            if (s, i) not in done]
    with ProcessPoolExecutor(a.workers) as ex, out.open("a") as fh:
        for rec in ex.map(run, jobs):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()


# ---------------------------------------------------------------- learning

def sgm(v, shift=1.0):
    v = np.asarray(v, float)
    return float(np.exp(np.mean(np.log(v + shift))) - shift)


def design(recs, mu=None, sd=None):
    X = np.array([[r["features"][k] for k in FEATS] for r in recs], float)
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd, mu, sd


def fit_ridge(X, y, lam):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    reg = lam * np.eye(Xb.shape[1])
    reg[-1, -1] = 0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def predict(w, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ w


def times(recs, mode):
    return np.array([r["modes"][mode]["wall"] for r in recs])


def ridge_policy(train, test, lam):
    Xtr, mu, sd = design(train)
    Xte, _, _ = design(test, mu, sd)
    base = np.log(times(train, "none") + 1)
    preds = [np.zeros(len(test))]
    for m in CHOICES[1:]:
        w = fit_ridge(Xtr, np.log(times(train, m) + 1) - base, lam)
        preds.append(predict(w, Xte))
    return np.argmin(np.vstack(preds), 0)


def threshold_policy(train, test, feat, mode):
    """cut with `mode` iff feature > θ, θ chosen to minimise train SGM time."""
    v = np.array([r["features"][feat] for r in train])
    tn, tm = times(train, "none"), times(train, mode)
    best = (sgm(tn), np.inf)
    for th in np.unique(v):
        best = min(best, (sgm(np.where(v > th, tm, tn)), th))
    th = best[1]
    vt = np.array([r["features"][feat] for r in test])
    return np.where(vt > th, CHOICES.index(mode), 0), th


def evaluate(test, choice, charge=True):
    T = np.vstack([times(test, m) for m in CHOICES])
    t = T[choice, np.arange(len(test))]
    if charge:
        t = t + np.array([r["feat_time"] for r in test])
    return t


def bootstrap_ratio(t, t0, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    lr = np.log(t + 1) - np.log(t0 + 1)
    bs = [np.mean(rng.choice(lr, len(lr))) for _ in range(n)]
    return float(np.exp(lr.mean())), np.exp(np.percentile(bs, [2.5, 97.5]))


def learn(a):
    from scipy.stats import wilcoxon
    recs = [json.loads(l) for p in a.files for l in Path(p).read_text().splitlines()]
    recs = [r for r in recs if all(r["modes"][m]["status"] == "optimal" for m in MODES)]
    train = [r for r in recs if r["seed"] in a.train]
    test = [r for r in recs if r["seed"] in a.test]
    lines = [f"train {len(train)} / test {len(test)} instances (all modes solved)"]

    # pick lambda by leave-one-seed-out CV on train
    seeds = sorted({r["seed"] for r in train})
    best_lam, best_cv = None, np.inf
    for lam in [0.1, 1, 10, 100, 1000]:
        ts = []
        for s in seeds:
            tr = [r for r in train if r["seed"] != s]
            va = [r for r in train if r["seed"] == s]
            ts.extend(evaluate(va, ridge_policy(tr, va, lam)))
        if sgm(ts) < best_cv:
            best_lam, best_cv = lam, sgm(ts)
    lines.append(f"ridge lambda {best_lam} (leave-one-seed-out CV)")

    t_none = times(test, "none")
    rows = {m: times(test, m) for m in CHOICES}
    T = np.vstack([rows[m] for m in CHOICES])
    rows["oracle (4 modes)"] = T.min(0)
    rows["noise oracle (none vs none_b)"] = np.minimum(t_none, times(test, "none_b"))
    ch = ridge_policy(train, test, best_lam)
    rows["learned ridge"] = evaluate(test, ch)
    th_ch, th = threshold_policy(train, test, "gain1", "zh_root")
    rows[f"rule gain1>{th:.3f} -> zh_root"] = evaluate(test, th_ch)
    fixed = {m: sgm(times(train, m)) for m in CHOICES}
    bf = min(fixed, key=fixed.get)
    lines.append(f"best fixed mode on train: {bf}")
    lines.append(f"{'policy':38s} {'SGM time':>9s} {'ratio vs none [95% CI]':>26s} {'p':>8s}")
    for name, t in rows.items():
        r, ci = bootstrap_ratio(t, t_none)
        d = t - t_none
        p = wilcoxon(d).pvalue if np.any(d) else float("nan")
        lines.append(f"{name:38s} {sgm(t):9.2f} {r:8.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {p:8.3g}")
    lines.append("learned choice counts: " + ", ".join(
        f"{m} {int((ch == i).sum())}" for i, m in enumerate(CHOICES)))
    lines.append("oracle choice counts: " + ", ".join(
        f"{m} {int((T.argmin(0) == i).sum())}" for i, m in enumerate(CHOICES)))
    lines.append(f"mean feature time {np.mean([r['feat_time'] for r in test]):.3f} s")
    s = "\n".join(lines)
    print(s)
    if a.out:
        Path(a.out).write_text(f"```\n{s}\n```\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--tier", default="easy")
    c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--n_instances", type=int, default=10)
    c.add_argument("--time_limit", type=float, default=300.0)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--out", required=True)
    l = sp.add_parser("learn")
    l.add_argument("files", nargs="+")
    l.add_argument("--train", type=int, nargs="+", required=True)
    l.add_argument("--test", type=int, nargs="+", required=True)
    l.add_argument("--out")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else learn(a)


if __name__ == "__main__":
    main()
