"""
Final sprint S2 (docs/research/final-sprint.md): candidate-specific replacement
pressure as a screen for non-incident priced rows that become slack.
Saved data only; same 4,000-pair sample as Stages 4A.2/4A.3.

    PYTHONPATH=. python tools/sprint_s2_pressure.py
"""
from bnb_wm.threads import limit
limit()
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import tools.stage4a2_checks as S
from tools.stage4a3_diag import sample, recall

EPS = 0.01
KS = (16, 32, 64)


def pressure(A, x, s, r, lb, ub, j, side, frac_ok):
    """Row pressure p = A q for the child of (j, side); side 0 = up, 1 = down."""
    n = A.shape[1]
    aj = A[:, j]
    if side == 1:                                               # down: deficits where j's coverage is removed
        d = np.maximum(x[j] * aj - s, 0.0)
    else:                                                       # up (2-step): excess lets fractional covers decrease
        e = (1 - x[j]) * aj
        fr = (lb < ub) & (x > 1e-6) & (x < 1 - 1e-6); fr[j] = False
        qdec = np.where(fr, (A.T @ e) * x, 0.0)
        d = np.maximum(A @ qdec - s, 0.0) * (aj == 0)
    free = lb < ub
    elig = free & ((r > 0) | (frac_ok & (r == 0) & (x > 1e-6) & (x < 1 - 1e-6)))
    elig[j] = False
    q = np.where(elig, (A.T @ d) * (ub - x) / (EPS + np.maximum(r, 0.0)), 0.0)
    return A @ q


def job(args):
    seed, picks = args
    A, b, c, d, bits = S.load(seed)
    pairs = S.match(d, bits)
    rng = np.random.default_rng(seed + 7)
    out = []
    for (t, u, side, j) in [pairs[i] for i in picks]:
        Pp, Cc = S.state(A, b, c, d, bits, t), S.state(A, b, c, d, bits, u)
        y, lb, ub, x = Pp["y"], Pp["lb"], Pp["ub"], Pp["x"]
        r = c - A.T @ y; r[np.abs(r) <= S.R_ZERO] = 0.0
        s = A @ x - b
        e = y * np.maximum(A @ Cc["x"] - b, 0.0)
        inc = A[:, j] > 0
        rows = np.flatnonzero((y > 0) & ~inc)                    # non-incident priced rows
        er = e[rows]
        if er.sum() <= 0:
            continue
        cols_near = A[np.flatnonzero(inc)].any(0)
        prox = (A[:, cols_near].sum(1)) / np.maximum(A.sum(1), 1)
        pa = pressure(A, x, s, r, lb, ub, j, side, False)
        pb = pressure(A, x, s, r, lb, ub, j, side, True)
        scores = {"random": None, "weight": y[rows], "proximity": prox[rows], "prop4a3": y[rows] * prox[rows],
                  "press_a": pa[rows], "press_b": pb[rows], "y_press_a": y[rows] * pa[rows], "y_press_b": y[rows] * pb[rows],
                  "hindsight": er}
        rec = dict(seed=seed, side=side, share=float(er.sum() / max(Cc["v"] - Pp["v"], 1e-12)))
        for K in KS:
            for nm, sc in scores.items():
                rec[f"{nm}_{K}"] = recall(er, sc, K, rng)
        out.append(rec)
    return out


def main():
    tasks = sample()
    res = []
    with get_context("spawn").Pool(4) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks)):
            res.extend(r); print(f"{i + 1}/{len(tasks)}", flush=True)
    names = ("random", "weight", "proximity", "prop4a3", "press_a", "press_b", "y_press_a", "y_press_b", "hindsight")
    lines = ["Final sprint S2 — replacement pressure: gain-weighted recall of NON-INCIDENT priced rows (mean over children)"]
    for side, sn in ((1, "down"), (0, "up (2-step analogue)")):
        X = [r for r in res if r["side"] == side]
        lines.append(f"-- {sn}: children {len(X)}; non-incident share of g median {np.median([r['share'] for r in X]):.3f} --")
        for K in KS:
            lines.append(f"  K={K:2d}: " + "  ".join(f"{nm} {np.nanmean([r[f'{nm}_{K}'] for r in X]):.3f}" for nm in names))
    X = [r for r in res if r["side"] == 1]
    best_prev = max(np.nanmean([r[f"{nm}_32"] for r in X]) for nm in ("random", "weight", "proximity", "prop4a3"))
    best_press = max(np.nanmean([r[f"{nm}_32"] for r in X]) for nm in ("press_a", "press_b", "y_press_a", "y_press_b"))
    lines.append(f"Bar (down, K=32: best pressure score beats random and all earlier scores): best pressure {best_press:.3f} vs best earlier "
                 f"{best_prev:.3f} -> {'PASS' if best_press > best_prev else 'FAIL'}")
    print("\n".join(lines))
    Path("results/stage4/sprint_s2.txt").write_text("\n".join(lines) + "\n")
    json.dump(res, open("results/stage4/sprint_s2_raw.json", "w"), default=float)


if __name__ == "__main__":
    main()
