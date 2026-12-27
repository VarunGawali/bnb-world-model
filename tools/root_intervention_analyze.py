"""Analyse CPU test 1 (tools/root_intervention.py).

python tools/root_intervention_analyze.py results/root_intervention/medium.jsonl
"""
import json, sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, wilcoxon

EARLY, MID, LATE = 128, 500, 2000
ROOT, DEEP = ("A", "B", "C"), ("A", "E", "F")


def at(log, n, col):
    """Value of column col at the last logged node count <= n."""
    v = log[0][col]
    for row in log:
        if row[0] <= n:
            v = row[col]
        else:
            break
    return v


def cross(log, target, cap):
    """(nodes, ordinary iterations) at the first node whose global LB >= target; None if censored."""
    for row in log:
        if row[0] > cap:
            break
        if row[1] is not None and row[1] >= target - 1e-12:
            return row[0], row[4]
    return None


def feats(r, L0, U0):
    lg = r["log"]
    gap = U0 - L0
    f = {}
    for q in (0.10, 0.20):
        c = cross(lg, L0 + q * gap, LATE)
        f[f"n{int(q*100)}"] = c[0] if c else None
        f[f"it{int(q*100)}"] = c[1] if c else None
        ce = cross(lg, L0 + q * gap, EARLY)
        f[f"it{int(q*100)}_early"] = ce[1] if ce else None
    for n in (EARLY, MID, LATE):
        f[f"p{n}"] = 100 * (at(lg, n, 1) - L0) / gap          # % of initial gap closed
        f[f"it@{n}"] = at(lg, n, 4)
    f["it_cap"] = at(lg, LATE, 4)
    return f


def early_key(f):
    """Selection at 128 nodes: fewest ordinary iterations to clear 10%; else highest LB@128."""
    return (0, f["it10_early"]) if f["it10_early"] is not None else (1, -f[f"p{EARLY}"])


def main(path):
    R = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        R[r["seed"]][r["arm"]] = r
    seeds = sorted(s for s in R if all(a in R[s] for a in "ABCDEF"))
    print(f"instances with all six arms: {len(seeds)}")
    F, info = {}, []
    for s in seeds:
        L0, U0 = R[s]["A"]["log"][0][1], R[s]["A"]["log"][0][2]
        for a in "ABCDEF":
            l0, u0 = R[s][a]["log"][0][1], R[s][a]["log"][0][2]
            assert abs(l0 - L0) < 1e-9 and abs(u0 - U0) < 1e-9, (s, a)
            assert R[s][a]["sha"] == R[s]["A"]["sha"]
        F[s] = {a: feats(R[s][a], L0, U0) for a in "ABCDEF"}
        e = R[s]["E"]["force"]
        info.append((s, e.get("node_index"), e.get("depth"), R[s]["B"]["force"].get("v3_choice"),
                     R[s]["D"]["force"].get("forced_v3_rank")))
    print("\nDeep intervention (E/F) node index / depth; root SB winner's v3 rank:")
    for s, ni, dp, _, rk in info:
        print(f"  {s}: node {ni} depth {dp} | SB winner = v3 rank {rk}")

    # censoring
    print("\nHit rate of 20% within 2,000 nodes:",
          {a: f"{sum(F[s][a]['it20'] is not None for s in seeds)}/{len(seeds)}" for a in "ABCDEF"})

    def it20(f):          # censored runs: iterations at the cap (a lower bound on the work)
        return f["it20"] if f["it20"] is not None else f["it_cap"]

    def compare(name, pick_x, pick_y):
        rat = np.array([it20(pick_x(s)) / it20(pick_y(s)) for s in seeds])
        d500 = np.array([pick_x(s)[f"p{MID}"] - pick_y(s)[f"p{MID}"] for s in seeds])
        d2k = np.array([pick_x(s)[f"p{LATE}"] - pick_y(s)[f"p{LATE}"] for s in seeds])
        gm = float(np.exp(np.mean(np.log(rat))))
        p = wilcoxon(np.log(rat)).pvalue if np.any(rat != 1) else 1.0
        print(f"  {name:28s} it20 ratio {gm:.3f} (W/L {int((rat < 1).sum())}/{int((rat > 1).sum())}, p {p:.3f})"
              f" | dLB@500 {d500.mean():+.3f} pp ({int((d500 > 0).sum())}/{int((d500 < 0).sum())})"
              f" | dLB@2000 {d2k.mean():+.3f} pp")
        return gm, d500.mean()

    sel = {s: {"root": min(ROOT, key=lambda a: early_key(F[s][a])),
               "deep": min(DEEP, key=lambda a: early_key(F[s][a]))} for s in seeds}
    print("\nEarly picks (root / deep):", {s: (sel[s]["root"], sel[s]["deep"]) for s in seeds})
    print("\n== Portfolio comparison (selected at 128 nodes, scored at 20% / 500 / 2,000) ==")
    gm, d = compare("root-best vs deep-best", lambda s: F[s][sel[s]["root"]], lambda s: F[s][sel[s]["deep"]])
    compare("root-best vs v3 (A)", lambda s: F[s][sel[s]["root"]], lambda s: F[s]["A"])
    compare("deep-best vs v3 (A)", lambda s: F[s][sel[s]["deep"]], lambda s: F[s]["A"])
    compare("exact SB root (D) vs v3", lambda s: F[s]["D"], lambda s: F[s]["A"])
    for a in "BCEF":
        compare(f"arm {a} vs v3", lambda s, a=a: F[s][a], lambda s: F[s]["A"])
    print(f"\nScreen (root vs deep): it20 ratio <= 0.95 -> {gm <= 0.95}; LB@500 no worse -> {d >= 0}")

    # ---- supplementary checks (selection-timing bias) ----
    print("\n== Supplementary: deep intervention timing vs the 10% selection crossing ==")
    before = 0
    for s, ni, dp, _, _ in info:
        n10 = F[s]["A"]["n10"]
        pre = n10 is not None and ni is not None and n10 <= ni
        before += int(pre)
        print(f"  {s}: deep node {ni} | A reaches 10% at node {n10} -> "
              f"{'10% reached BEFORE intervention' if pre else 'intervention first'}")
    print(f"  10% crossing before the deep intervention on {before}/{len(seeds)} instances")
    tie_deep = sum(len({early_key(F[s][a]) for a in DEEP}) < 3 for s in seeds)
    tie_root = sum(len({early_key(F[s][a]) for a in ROOT}) < 3 for s in seeds)
    print(f"  instances with tied early keys: deep {{A,E,F}} {tie_deep}/{len(seeds)}, "
          f"root {{A,B,C}} {tie_root}/{len(seeds)} (ties resolve to A)")

    print("\n== Supplementary: both portfolios selected by LB at 128 nodes ==")
    sel2 = {s: {g: max(arms, key=lambda a: F[s][a][f"p{EARLY}"]) for g, arms in (("root", ROOT), ("deep", DEEP))}
            for s in seeds}
    print("  picks:", {s: (sel2[s]["root"], sel2[s]["deep"]) for s in seeds})
    compare("root-best vs deep-best (LB128)", lambda s: F[s][sel2[s]["root"]], lambda s: F[s][sel2[s]["deep"]])
    compare("root-best vs v3 (LB128)", lambda s: F[s][sel2[s]["root"]], lambda s: F[s]["A"])
    compare("deep-best vs v3 (LB128)", lambda s: F[s][sel2[s]["deep"]], lambda s: F[s]["A"])

    print("\n== Supplementary: ordinary iterations from 10% to 20% (work after the selection signal) ==")
    def w1020(f):
        return None if f["it10"] is None or f["it20"] is None else f["it20"] - f["it10"]
    for name, pk in (("selection by it10", sel), ("selection by LB128", sel2)):
        for x, y in (("root", "deep"), ("root", None), ("deep", None)):
            pairs = [(w1020(F[s][pk[s][x]]), w1020(F[s][pk[s][y]] if y else F[s]["A"])) for s in seeds]
            pairs = [(a_, b_) for a_, b_ in pairs if a_ and b_]
            if not pairs:
                continue
            rat = np.array([a_ / b_ for a_, b_ in pairs])
            print(f"  {name:19s} {x}-best vs {y + '-best' if y else 'v3'}: ratio {np.exp(np.mean(np.log(rat))):.3f} "
                  f"(W/L {int((rat < 1).sum())}/{int((rat > 1).sum())}, n {len(rat)})")
    for a in "BCDEF":
        pairs = [(w1020(F[s][a]), w1020(F[s]["A"])) for s in seeds]
        rat = np.array([a_ / b_ for a_, b_ in pairs if a_ and b_])
        if len(rat):
            print(f"  arm {a} vs v3: ratio {np.exp(np.mean(np.log(rat))):.3f} (W/L {int((rat < 1).sum())}/{int((rat > 1).sum())})")

    print("\n== Persistence of action quality (within instance) ==")
    for grp, arms in (("root {A,B,C}", ROOT), ("deep {A,E,F}", DEEP), ("all six", tuple("ABCDEF"))):
        rho5, rho2, reg5, reg2, rev5, rev2, spread = [], [], [], [], [], [], []
        for s in seeds:
            early = [F[s][a][f"p{EARLY}"] for a in arms]
            mid = [F[s][a][f"p{MID}"] for a in arms]
            late = [F[s][a][f"p{LATE}"] for a in arms]
            if np.ptp(early) > 0 and np.ptp(mid) > 0:
                rho5.append(spearmanr(early, mid).correlation)
            if np.ptp(early) > 0 and np.ptp(late) > 0:
                rho2.append(spearmanr(early, late).correlation)
            w = min(arms, key=lambda a: early_key(F[s][a]))
            reg5.append(max(mid) - F[s][w][f"p{MID}"]); reg2.append(max(late) - F[s][w][f"p{LATE}"])
            rev5.append(int(arms[int(np.argmax(mid))] != w)); rev2.append(int(arms[int(np.argmax(late))] != w))
            spread.append((np.ptp(early), np.ptp(mid), np.ptp(late)))
        sp = np.mean(spread, axis=0)
        print(f"  {grp:13s} Spearman(LB@128, LB@500) {np.mean(rho5):+.2f} | (LB@128, LB@2000) {np.mean(rho2):+.2f}"
              f" | early-winner regret @500 {np.mean(reg5):.3f} pp, @2000 {np.mean(reg2):.3f} pp"
              f" | reversals @500 {np.mean(rev5):.0%}, @2000 {np.mean(rev2):.0%}"
              f" | arm spread (pp) @128/500/2000 {sp[0]:.3f}/{sp[1]:.3f}/{sp[2]:.3f}")

    print("\n== Means per arm ==")
    cols = ["n10", "n20", "it20", f"p{EARLY}", f"p{MID}", f"p{LATE}"]
    print("arm " + " ".join(f"{c:>10s}" for c in cols) + "   wall  spec_lp")
    for a in "ABCDEF":
        vals = []
        for c in cols:
            v = [F[s][a][c] for s in seeds if F[s][a][c] is not None]
            vals.append(np.mean(v) if v else np.nan)
        print(f"{a:3s} " + " ".join(f"{v:10.4g}" for v in vals) +
              f" {np.mean([R[s][a]['wall'] for s in seeds]):6.1f} {np.mean([R[s][a]['spec_lp'] for s in seeds]):7.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
