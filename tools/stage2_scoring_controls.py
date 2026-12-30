"""
Exploratory (post hoc) check of aggregation controls on the committed Stage 2 data.

python tools/stage2_scoring_controls.py results/latent_corr/stage2_medium.jsonl

Re-derives the two-step oracles of tools/stage2_analyze.py and scores, on A-3's
top-3 with exact parent SB gains only:
  SB3     g0*g1
  SUM3    g0+g1
  OFFSET3 (g0+m)(g1+m), m = weaker gain of the SB3 winner (common to all three)
  ADD3    the pre-registered exact additive planner
plus the crossed cells A-D, to reproduce the interaction contrast (A-B)-(C-D).
Not pre-registered: hypothesis-generating only.
"""
import argparse, json
from statistics import mean
from tools.stage2_analyze import prod, ok, argmax, child_gains, EPS, SHORT


def node_scores(row):
    v0, cap = row["v0"], row["cap"]
    top = [str(j) for j in row["top"]]
    short = top[:SHORT]
    rank = {j: i for i, j in enumerate(top)}
    par = {j: g for j, g in row["par_sb"].items() if ok(g)}
    if not all(j in par for j in short):
        return None
    P1 = {j: prod(par[j]) for j in par}
    sb3 = argmax(short, P1, rank)
    S = {k: {} for k in ("full", "full_sup", "add", "A", "B", "C", "D")}
    for a in short:
        g2 = {k: [] for k in S}
        for side, key in enumerate(("u", "d")):
            kid = row["kids"][f"{a}:{key}"]
            if kid["status"] not in ("ok", "infeasible"):
                return None
            if kid["status"] == "infeasible" or kid.get("closed"):
                for k in S:
                    g2[k].append(cap)
                continue
            if any(not ok(g) for g in kid["sb"].values()):
                return None
            cg, gc = child_gains(kid, cap, v0)
            if not cg:
                return None
            Pc = {k: prod(g) for k, g in cg.items()}
            crank = {k: i for i, k in enumerate(map(str, kid["a3"]))}
            W = lambda k: min(cap, gc + min(cg[k]))
            g2["full"].append(W(argmax(list(cg), Pc, crank)))
            g2["full_sup"].append(W(max(cg, key=lambda k: (W(k), Pc[k], -crank.get(k, 1e9)))))
            inh_par = [k for k in short if k != a and k in par]
            kadd = argmax(inh_par, P1, rank) if inh_par else None
            g2["add"].append(min(cap, par[a][side]) if kadd is None
                             else min(cap, par[a][side] + min(par[kadd])))
            inh_c = [k for k in short if k != a and k in cg and k in par]
            ref_c = [k for k in map(str, kid["a3"][:3]) if k in cg and k in par]
            if not (inh_c and ref_c):
                return None
            for X, pool, exact in (("A", inh_c, False), ("B", inh_c, True), ("C", ref_c, False), ("D", ref_c, True)):
                if exact:
                    g2[X].append(W(argmax(pool, Pc, crank)))
                else:
                    g2[X].append(min(cap, par[a][side] + min(par[argmax(pool, P1, rank)])))
        for k in S:
            S[k][a] = max(g2[k][0], EPS) * max(g2[k][1], EPS)
    m = min(par[sb3])
    choice = {"A3": short[0], "SB3": sb3,
              "SUM3": argmax(short, {j: sum(par[j]) for j in short}, rank),
              "OFFSET3": argmax(short, {j: (par[j][0] + m) * (par[j][1] + m) for j in short}, rank),
              "ADD3": argmax(short, S["add"], rank),
              **{f"X_{c}": argmax(short, S[c], rank) for c in "ABCD"}}
    out = {}
    for oname, okey in (("primary", "full"), ("sup", "full_sup")):
        bestf = max(S[okey].values())
        for n, j in choice.items():
            out[(oname, n)] = 1 - S[okey][j] / bestf
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    a = ap.parse_args()
    runs = [json.loads(l) for l in open(a.jsonl)]
    per = []
    for r in runs:
        rows = [x for x in map(node_scores, r["rows"]) if x is not None]
        per.append({k: mean(x[k] for x in rows) for k in rows[0]})
        print(f"instance {r['seed']}: {len(rows)} nodes used")
    names = ["A3", "SB3", "SUM3", "OFFSET3", "ADD3", "X_A", "X_B", "X_C", "X_D"]
    print(f"\n{'rule':8s} {'primary':>9s} {'sup':>8s}   per-instance primary")
    for n in names:
        print(f"{n:8s} {mean(p[('primary', n)] for p in per):9.4f} {mean(p[('sup', n)] for p in per):8.4f}   "
              + " ".join(f"{p[('primary', n)]:.4f}" for p in per))
    for o in ("primary", "sup"):
        w = sum(p[(o, "SUM3")] < p[(o, "ADD3")] for p in per)
        print(f"SUM3 better than ADD3 ({o}): {w}/{len(per)} instances")
    ic = [(p[("primary", "X_A")] - p[("primary", "X_B")]) - (p[("primary", "X_C")] - p[("primary", "X_D")]) for p in per]
    h = mean(p[("primary", "SB3")] for p in per)
    print(f"interaction contrast (A-B)-(C-D): {mean(ic):+.5f} ({mean(ic) / h:+.1%} of SB3's {h:.4f}); "
          f"per instance " + " ".join(f"{x:+.4f}" for x in ic))


if __name__ == "__main__":
    main()
