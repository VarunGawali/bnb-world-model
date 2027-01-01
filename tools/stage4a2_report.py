"""
Stage 4A.2 Q1-Q3 report (docs/research/stage4a2-active-system.md §7).

    PYTHONPATH=. python tools/stage4a2_report.py
"""
import json
from pathlib import Path

import numpy as np

KS = (1, 2, 5, 10)


def q(x, p):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return float(np.quantile(x, p)) if len(x) else np.nan


def main():
    D = json.load(open("results/stage4/stage4a2_raw.json"))
    R = D["rows"]
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("Stage 4A.2 Q1-Q3 — exploratory (spec committed before execution); matched pairs, fixed stratified sample")
    P(f"matched pairs available per (side_traj-parity): {D['strata']}; sampled {len(R)}")
    P("selection bias: chosen, processed branches only; no counterfactual ranking claim.\n")
    # ---------------- Q1
    P("== Q1: active-system geometry ==")
    for w in ("parent", "child"):
        T = np.array([r["q1"][w]["T"] for r in R]); Pn = np.array([r["q1"][w]["P"] for r in R]); F = np.array([r["q1"][w]["F"] for r in R])
        for sysn in ("TF", "PF"):
            g = [r["q1"][w][sysn] for r in R]
            sq = np.mean([x["rows"] == x["cols"] for x in g])
            fr = np.mean([x["rank"] == min(x["rows"], x["cols"]) for x in g])
            cond = [x["cond"] for x in g if x["rows"] == x["cols"] and np.isfinite(x["cond"])]
            P(f"  {w:6s} A[{sysn[0]},F]: square {sq:.3f}; full rank {fr:.3f}; cond (square) median {np.median(cond) if cond else np.nan:.0f}, "
              f"p90 {q(cond, .9):.0f}, max {max(cond) if cond else np.nan:.0f}")
        P(f"  {w:6s} |T| median {np.median(T):.0f}, |P| median {np.median(Pn):.0f}, |F| median {np.median(F):.0f}; "
          f"|T|=|F| {np.mean(T == F):.3f}, |P|=|F| {np.mean(Pn == F):.3f}, |P|<|T| {np.mean(Pn < T):.3f}")
    # ---------------- Q2
    P("\n== Q2: structural compression ==")
    Q2 = [r["q2"] for r in R]
    f = lambda k: np.array([x[k] for x in Q2], float)
    P(f"  fractional columns: retained median {np.median(f('F_ret')):.0f}, entering {np.median(f('F_enter')):.0f}, leaving {np.median(f('F_leave')):.0f}")
    P(f"  priced rows: retained median {np.median(f('P_ret')):.0f}, entering {np.median(f('P_enter')):.0f}, leaving {np.median(f('P_leave')):.0f}")
    P(f"  balance residual ‖A[:,F_s]ᵀΔy‖∞: median {np.median(f('balance_resid')):.1e}, max {f('balance_resid').max():.1e}")
    P(f"  null-space dimension |U| − rank(A[U,F_s]): median {np.median(f('null_dim')):.0f} (IQR {q(f('null_dim'), .25):.0f}-{q(f('null_dim'), .75):.0f}); "
      f"|U| median {np.median(f('U')):.0f}")
    P(f"  Δr on parent-fractional columns: share on leaving columns median {np.nanmedian(f('share_leave')):.3f}, on retained {np.nanmedian(f('share_Fs')):.3f}; "
      f"nonzeros median {np.median(f('nnz_drFp')):.0f}")
    P(f"  share of all-column ‖Δr‖₁ inside the parent fractional set: median {np.nanmedian(f('share_inFp_of_all')):.3f}")
    # ---------------- Q3
    P("\n== Q3: reconstruction from (perturbed) child active sets; failures count as R = 0 ==")

    def summ(items):
        items = [x for x in items if x is not None]
        if not items:
            return None
        Rv = np.array([x["R"] if x["ok"] and np.isfinite(x["R"]) else 0.0 for x in items])
        return dict(n=len(items), ok=np.mean([x["ok"] for x in items]), sing=np.mean([x["singular"] for x in items]),
                    neg=np.mean([x["neg"] for x in items if x["ok"]]) if any(x["ok"] for x in items) else np.nan,
                    resid=q([x["resid"] for x in items if x["ok"]], .5), med=float(np.median(Rv)), q25=float(np.quantile(Rv, .25)),
                    mean=float(Rv.mean()), any=float(np.mean(Rv > 0.01)), high=float(np.mean(Rv > 0.5)))

    def table(sel, title):
        X = [r for r in R if sel(r)]
        P(f"\n-- {title} (pairs {len(X)}) --")
        P(f"  {'case':10s} {'n':>6s} {'ok':>6s} {'singular':>8s} {'neg>0':>6s} {'resid':>8s} {'median R':>9s} {'q25 R':>7s} {'mean R':>7s} {'R>1%':>6s} {'R>50%':>6s}")
        cases = [("k0", lambda r: [r["q3"]["k0"]])] + \
                [(f"{kind}{k}", (lambda kind, k: lambda r: r["q3"][f"{kind}{k}"])(kind, k)) for kind in ("row", "col", "comb", "missed") for k in KS] + \
                [("all_missed", lambda r: [r["q3"]["all_missed"]])]
        out = {}
        for name, get in cases:
            s = summ([z for r in X for z in get(r)])
            if s is None:
                continue
            out[name] = s
            P(f"  {name:10s} {s['n']:6d} {s['ok']:6.3f} {s['sing']:8.3f} {s['neg']:6.3f} {s['resid']:8.1e} {s['med']:9.3f} {s['q25']:7.3f} {s['mean']:7.3f} {s['any']:6.3f} {s['high']:6.3f}")
        return out

    res = {"all": table(lambda r: True, "all")}
    for side, sn in ((0, "up"), (1, "down")):
        res[sn] = table(lambda r, side=side: r["side"] == side, f"side {sn}")
    for tr in ("a3", "sb3"):
        res[tr] = table(lambda r, tr=tr: r["traj"] == tr, f"trajectory {tr}")
    # sibling product where both children of a parent are in the sample
    byp = {}
    for r in R:
        byp.setdefault((r["seed"], r["t"]), {})[r["side"]] = r
    pairs = [v for v in byp.values() if len(v) == 2]
    P(f"\nsibling pairs with both children sampled: {len(pairs)} (parents with both children matched in the data: "
      f"{np.mean([r['both_matched'] for r in R]):.3f} of sampled pairs)")
    if pairs:
        for name in ("k0", "row1", "col1", "comb1", "missed1"):
            vals = []
            for v in pairs:
                a, b = v[0]["q3"][name], v[1]["q3"][name]
                a = a if isinstance(a, list) else [a]; b = b if isinstance(b, list) else [b]
                for x, y in zip(a, b):
                    if x is None or y is None:
                        continue
                    ra = x["R"] if x["ok"] else 0.0; rb = y["R"] if y["ok"] else 0.0
                    vals.append(ra * rb)
            P(f"  product recovery R_up·R_down, {name}: median {np.median(vals):.3f}, mean {np.mean(vals):.3f}")
    Path("results/stage4/stage4a2_report.txt").write_text("\n".join(lines) + "\n")
    json.dump(res, open("results/stage4/stage4a2_summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
