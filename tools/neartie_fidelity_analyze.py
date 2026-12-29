"""
Supplementary probe-fidelity analysis for the near-tie screen (reads recorded
data only; the screen itself is unchanged). Pre-registered as a supplement in
results/latent_corr/neartie_preregistration.md.

Real child vs probe, for A-3's chosen variable: same bounds, same LP (no cuts),
same warm basis (parent's optimal basis). Only difference: the probe instance
calls clearSolver() first; the main persistent HiGHS keeps its internal state
(factorisation, pricing weights, previous pivots). LP optimal values are unique,
so bound gains are unaffected; only work can differ.

python tools/neartie_fidelity_analyze.py results/latent_corr/neartie_medium.jsonl
"""
import json, sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr


def _sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return spearmanr(a, b).correlation


def _summ(name, pred, real):
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    if len(pred) == 0:
        print(f"  {name:28s} n 0")
        return
    ratio = (real + 1) / (pred + 1)
    print(f"  {name:28s} n {len(pred):6d} | Spearman {_sp(pred, real):6.3f} | median real/pred {np.median(ratio):5.2f} "
          f"| IQR {np.percentile(ratio, 25):.2f}–{np.percentile(ratio, 75):.2f} | exact {np.mean(pred == real):5.1%}")


def _pairs(R, a, b, field):
    """Per-candidate-side pairs (a vs b) of iterations (field 1) or seconds (field 2)."""
    xs, ys = [], []
    for r in R:
        for row in r["rows"]:
            if a not in row or b not in row:
                continue
            for j, sa in row[a].items():
                sb = row[b].get(j)
                if sb is None:
                    continue
                for pa, pb in zip(sa, sb):
                    if pa[3] == "ok" and pb[3] == "ok":
                        xs.append(pa[field]); ys.append(pb[field])
    return np.array(xs, float), np.array(ys, float)


def main(paths):
    R = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    print(f"instances {[r['seed'] for r in R]} (n = {len(R)})")

    # ---- 1. probe vs real child, A-3's choice
    recs = []   # (seed, depth, side, pred_it, real_it, pred_s, real_s, order_gap)
    for r in R:
        for row in r["rows"]:
            pr = row["h1"].get(str(row["choice"]))
            if pr is None:
                continue
            for kid, side, sd in zip(row["kids"], pr, ("up", "down")):
                p = r["proc"].get(str(kid))
                if p is None or side[3] != "ok":
                    continue
                recs.append((r["seed"], row["depth"], sd, side[1], p[1], side[2], p[2], p[0] - row["n_at"]))
    if not recs:
        print("no processed children")
        return
    S = np.array([x[0] for x in recs]); D = np.array([x[1] for x in recs]); SD = np.array([x[2] for x in recs])
    PI = np.array([x[3] for x in recs], float); RI = np.array([x[4] for x in recs], float)
    PS = np.array([x[5] for x in recs], float); RS = np.array([x[6] for x in recs], float)
    GAP = np.array([x[7] for x in recs], float)

    print("\n== 1. probe (cleared, warm from parent basis) vs real child LP, A-3's chosen variable ==")
    _summ("iterations, all", PI, RI)
    _summ("seconds, all", PS, RS)
    print("  pooled Spearman mixes instances; per-instance Spearman (iterations):",
          " ".join(f"{_sp(PI[S == s], RI[S == s]):.2f}" for s in sorted(set(S))))

    print("\n== 2. by depth ==")
    for lo, hi in ((4, 6), (7, 9), (10, 12), (13, 16), (17, 99)):
        m = (D >= lo) & (D <= hi)
        _summ(f"depth {lo}–{hi if hi < 99 else '+'} (iterations)", PI[m], RI[m])

    print("\n== 3. up vs down child ==")
    for sd in ("up", "down"):
        m = SD == sd
        _summ(f"{sd} (iterations)", PI[m], RI[m])

    print("\n== 4. by delay between branching and the real child's solve (nodes processed in between) ==")
    for lo, hi in ((0, 1), (2, 10), (11, 100), (101, 10 ** 9)):
        m = (GAP >= lo) & (GAP <= hi)
        _summ(f"delay {lo}–{hi if hi < 10 ** 9 else '+'}", PI[m], RI[m])

    print("\n== 5. reproducibility across probe histories (iterations, per candidate side, status ok) ==")
    for a, b, lab in (("h1", "h1r", "h1 vs h1r (identical repeat)"),
                      ("h1", "h2", "h1 vs h2 (alternative parent basis)"),
                      ("h1", "h3", "h1 vs h3 (children cold)")):
        x, y = _pairs(R, a, b, 1)
        _summ(lab, x, y)
    x, y = _pairs(R, "h1", "h1r", 2)
    _summ("h1 vs h1r seconds", x, y)

    print("\n== 6. is iterations an adequate cost proxy? (Spearman iterations vs seconds) ==")
    xi, xs = [], []
    for r in R:
        for row in r["rows"]:
            for sides in row["h1"].values():
                for s in sides:
                    if s[3] == "ok":
                        xi.append(s[1]); xs.append(s[2])
    print(f"  probes (h1): {_sp(xi, xs):.3f} (n {len(xi)}) | real children (A-3 choice): {_sp(RI, RS):.3f} (n {len(RI)})")
    allp = [(p[1], p[2]) for r in R for p in r["proc"].values()]
    print(f"  all real node LPs: {_sp([a for a, _ in allp], [b for _, b in allp]):.3f} (n {len(allp)})")

    print("\n== 7. within-node work ranking: does the probe ranking of up vs down match the real ranking? ==")
    agree, tot = 0, 0
    for r in R:
        for row in r["rows"]:
            pr = row["h1"].get(str(row["choice"]))
            ks = [r["proc"].get(str(k)) for k in row["kids"]]
            if pr is None or any(k is None for k in ks) or any(s[3] != "ok" for s in pr):
                continue
            dp, dr = pr[0][1] - pr[1][1], ks[0][1] - ks[1][1]
            if dp == 0 or dr == 0:
                continue
            tot += 1; agree += (dp > 0) == (dr > 0)
    print(f"  up-vs-down order agreement {agree}/{tot} = {agree / max(tot, 1):.1%} (50% = chance)")

    print("\n== classification (pre-registered supplement) ==")
    rep = _pairs(R, "h1", "h1r", 1)
    rep_ok = len(rep[0]) > 0 and np.mean(rep[0] == rep[1]) >= 0.95
    fid = _sp(PI, RI)
    print(f"  probe reproducible (h1 = h1r on ≥ 95% of sides): {'yes' if rep_ok else 'NO'}")
    print(f"  probe fidelity to real work (Spearman ≥ 0.5): {'yes' if fid >= 0.5 else 'NO'} ({fid:.3f})")
    if rep_ok and fid < 0.5:
        print("  → probes are reproducible in isolation but do not predict the persistent solver's work:")
        print("    work depends on internal solver state beyond (bounds, basis). A failed deployment gate")
        print("    is then INCONCLUSIVE about real child-work savings.")


if __name__ == "__main__":
    main(sys.argv[1:])
