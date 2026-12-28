"""Analyse CPU test 2 against results/macro_action/medium_preregistration.md.

python tools/macro_action_analyze.py results/macro_action/medium.jsonl
"""
import json, sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import wilcoxon

WINDOWS = [(0, 64), (0, 256), (128, 128), (500, 256)]
SWITCH = ["P0", "P1", "P3", "P4", "P5a", "P5b"]
FIXED = ["P0", "P1", "P2", "P3", "P5a"]
CAP = 1000


def at(log, n, col):
    v = log[0][col]
    for row in log:
        if row[0] <= n:
            v = row[col]
        else:
            break
    return v


def at_budget(log, col, budget):
    """LB at the last node whose cumulative value in column col is <= budget."""
    v = log[0][1]
    for row in log:
        if row[col] <= budget:
            v = row[1]
        else:
            break
    return v


def work_to(log, T):
    for row in log:
        if row[1] is not None and row[1] >= T - 1e-12:
            return row[4], False
    return log[-1][4], True


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


def main(path):
    R = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        R[r["seed"]][tuple(r["spec"])] = r
    seeds = sorted(R)
    base_key = ("fixed", "P2")
    L0 = {s: R[s][base_key]["log"][0][1] for s in seeds}
    U0 = {s: R[s][base_key]["log"][0][2] for s in seeds}
    gap = {s: U0[s] - L0[s] for s in seeds}
    pp = lambda s, v: 100 * (v - L0[s]) / gap[s]

    # ---- per-segment table
    segs = []
    for s in seeds:
        base = R[s][base_key]["log"]
        for (c, h) in WINDOWS:
            e = c + h
            T = at(base, e, 1)
            wb, _ = work_to(base, T)
            it_b, t_b = at(base, e, 4), at(base, e, 5)
            row = dict(seed=s, win=(c, h), ratio={"P2": 1.0}, cens={"P2": False},
                       lb_end={"P2": pp(s, T)}, lb_cap={"P2": pp(s, at(base, CAP, 1))},
                       lb_iter={"P2": pp(s, T)}, lb_wall={"P2": pp(s, T)}, beh={})
            for S in SWITCH:
                k = ("switch", S, c, h)
                if k not in R[s]:
                    continue
                r = R[s][k]; lg = r["log"]
                w, cz = work_to(lg, T)
                row["ratio"][S] = w / wb; row["cens"][S] = cz
                row["lb_end"][S] = pp(s, at(lg, e, 1)); row["lb_cap"][S] = pp(s, at(lg, CAP, 1))
                row["lb_iter"][S] = pp(s, at_budget(lg, 4, it_b))
                row["lb_wall"][S] = pp(s, at_budget(lg, 5, t_b))
                win = [x for x in r["exp"] if x[5] == S]
                row["beh"][S] = (len(win), sum(x[2] for x in win), sum(x[3] != x[4] for x in win),
                                 float(np.mean([x[1] for x in win])) if win else np.nan,
                                 r["spec_lp"], r["encode_time"])
            segs.append(row)
    print(f"instances {len(seeds)}, segments {len(segs)}")

    print("\n== Behaviour in the window (mean per segment): expansions / neural / differ-from-PC0 / mean depth / spec LPs ==")
    for (c, h) in WINDOWS:
        ss = [g for g in segs if g["win"] == (c, h)]
        parts = []
        for S in SWITCH:
            b = [g["beh"][S] for g in ss if S in g["beh"]]
            if b:
                m = np.nanmean(np.array(b, dtype=float), axis=0)
                parts.append(f"{S}: {m[0]:.0f}/{m[1]:.0f}/{m[2]:.0f}/d{m[3]:.1f}/{m[4]:.0f}")
        print(f"  window {c}+{h}: " + " | ".join(parts))

    def portfolio(g, arms, key="ratio"):
        av = [a for a in arms if a in g[key]]
        return min(av, key=lambda a: g["ratio"][a]) if key == "ratio" else None

    print("\n== Work ratio to reach base's LB at window end (geo mean over segments; <1 = less work) ==")
    for wnd in WINDOWS + [None]:
        ss = segs if wnd is None else [g for g in segs if g["win"] == wnd]
        lab = "all" if wnd is None else f"{wnd[0]}+{wnd[1]}"
        txt = " ".join(f"{S} {gm([g['ratio'][S] for g in ss if S in g['ratio']]):.3f}" for S in SWITCH)
        cz = sum(g["cens"].get(S, False) for g in ss for S in SWITCH)
        print(f"  {lab:8s} {txt}  (censored {cz})")

    print("\n== Primary screen ==")
    struct = [min(g["ratio"][a] for a in ("P2", "P0", "P3") if a in g["ratio"]) for g in segs]
    pert = [min(g["ratio"][a] for a in ("P2", "P5a", "P5b") if a in g["ratio"]) for g in segs]
    allbest = [min(g["ratio"].values()) for g in segs]
    d = np.log(struct) - np.log(pert)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    c1 = gm(struct) <= 0.95 and np.mean(d) < 0 and p < 0.05
    print(f"  1. structured best-of-3 {{P2,P0,P3}} {gm(struct):.3f} vs perturbation best-of-3 {{P2,P5a,P5b}} "
          f"{gm(pert):.3f} (struct better on {int((d < 0).sum())}, worse {int((d > 0).sum())}, p {p:.3f}) -> {c1}")
    print(f"     best-of-all seven {gm(allbest):.3f}")
    win_s = [min(("P2", "P0", "P3"), key=lambda a: g["ratio"].get(a, np.inf)) for g in segs]
    dcap = [g["lb_cap"][w] - g["lb_cap"]["P2"] for g, w in zip(segs, win_s)]
    c2 = np.mean(dcap) >= 0
    print(f"  2. structured winner's LB@1000 vs base: {np.mean(dcap):+.3f} pp -> {c2}")
    cnt = Counter(min(g["ratio"], key=g["ratio"].get) for g in segs)
    share = {k: v / len(segs) for k, v in cnt.items()}
    c3 = sum(v >= 0.2 for v in share.values()) >= 2
    print(f"  3. winners over all seven: {dict(cnt)} -> {c3}")
    dw = [g["lb_wall"][w] - g["lb_wall"]["P2"] for g, w in zip(segs, win_s)]
    di = [g["lb_iter"][w] - g["lb_iter"]["P2"] for g, w in zip(segs, win_s)]
    c4 = np.mean(dw) > 0
    print(f"  4. structured winner at matched wall time {np.mean(dw):+.3f} pp, matched iterations {np.mean(di):+.3f} pp -> {c4}")
    print(f"  SCREEN PASSED: {c1 and c2 and c3 and c4}")

    print("\n== Per strategy vs base, LB at window end / matched iterations / matched wall / LB@1000 (pp of initial gap) ==")
    for S in SWITCH:
        for key in ("lb_end", "lb_iter", "lb_wall", "lb_cap"):
            pass
        vals = {key: np.array([g[key][S] - g[key]["P2"] for g in segs if S in g[key]])
                for key in ("lb_end", "lb_iter", "lb_wall", "lb_cap")}
        print(f"  {S:4s} " + " | ".join(f"{k} {v.mean():+.3f} ({int((v > 0).sum())}/{int((v < 0).sum())})"
                                       for k, v in vals.items()))

    print("\n== Fixed strategies (whole run): LB@1000, pp of initial gap; wall ==")
    fx = {S: [pp(s, R[s][("fixed", S)]["bound"]) for s in seeds if ("fixed", S) in R[s]] for S in FIXED}
    for S in FIXED:
        w = np.mean([R[s][("fixed", S)]["wall"] for s in seeds if ("fixed", S) in R[s]])
        print(f"  {S:4s} {np.mean(fx[S]):.3f}  wall {w:.0f} s")
    glob = max(FIXED, key=lambda S: np.mean(fx[S]))
    inst = np.mean([max(fx[S][i] for S in FIXED) for i in range(len(seeds))])
    print(f"  globally best fixed: {glob} {np.mean(fx[glob]):.3f} | instance-best fixed {inst:.3f} "
          f"(+{inst - np.mean(fx[glob]):.3f})")
    sw = np.mean([max(g["lb_cap"].values()) for g in segs])
    print(f"  segment-best single switch (LB@1000, mean over segments): {sw:.3f} vs base {np.mean([g['lb_cap']['P2'] for g in segs]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
