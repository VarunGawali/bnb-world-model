"""Analyse CPU test 6 Stage 2 (pilot or confirmation), reference hyb-6.

python tools/latent_anchor_solver_analyze.py results/latent_corr/anchor_solver_pilot.jsonl
"""
import json, sys, warnings
import numpy as np
from scipy.stats import wilcoxon

from tools.latent_prop_solver_analyze import at, auc

warnings.filterwarnings("ignore")
T = 120.0
REF = "hyb-6"
LAB = {"hyb": "hybrid (v3 ≤ d, PC-0 below)", "A": "fixed-anchor scorer", "B": "copy+G (inc)", "C": "pretrained dyn+G (inc)",
       "D": "new transition+G (inc)", "R": "random dyn+G (inc)"}


def first_t(log, n):
    for row in log:
        if row[0] >= n:
            return row[5]
    return np.nan


def main(path):
    R = {}
    for l in open(path):
        r = json.loads(l); R.setdefault(r["seed"], {})[f"{r['kind']}-{r['anchor']}"] = r
    cfgs = sorted({c for s in R for c in R[s]}, key=lambda c: (-int(c.split("-")[1]), "hybABCDR".index(c.split("-")[0][0])))
    seeds = sorted(s for s in R if all(c in R[s] for c in cfgs))
    n = len(seeds)
    print(f"instances {seeds}; configurations {len(cfgs)}")
    viol = [(s, c, R[s][c]["thread_violations"]) for s in seeds for c in cfgs if R[s][c]["thread_violations"]]
    print(f"thread violations: {viol or 'none'}; load1 before runs: min {min(R[s][c]['load1_before'] for s in seeds for c in cfgs):.2f} "
          f"max {max(R[s][c]['load1_before'] for s in seeds for c in cfgs):.2f}")
    bad = [(s, c) for s in seeds for c in cfgs if R[s][c]["obj"] is not None and R[s][c]["bound"] is not None
           and R[s][c]["bound"] > R[s][c]["obj"] + 1e-6]
    print(f"certification: LB > incumbent: {bad or 'none'}; statuses {sorted({R[s][c]['status'] for s in seeds for c in cfgs})}")
    L0 = {s: R[s][REF]["log"][0][1] for s in seeds}
    U0 = {s: [row[2] for row in R[s][REF]["log"] if row[2] is not None and np.isfinite(row[2])][0] for s in seeds}
    pp = lambda s, v: 100 * (v - L0[s]) / (U0[s] - L0[s])

    def table(name, f, fmt="{:7.3f}"):
        vals = {c: np.array([f(s, c) for s in seeds], dtype=float) for c in cfgs}
        print(f"\n== {name} (mean | Δ vs {REF} | wins/losses" + (" | Wilcoxon p)" if n >= 6 else ")") + " ==")
        for c in cfgs:
            d = vals[c] - vals[REF]
            p = f" p {wilcoxon(d).pvalue:.3f}" if n >= 6 and c != REF and np.any(d != 0) else ""
            k, dd = c.split("-")
            print(f"  {c:6s} {LAB[k]:28s} " + fmt.format(np.nanmean(vals[c])) + f"  Δ {np.nanmean(d):+8.3f}  ({int((d > 0).sum())}/{int((d < 0).sum())}){p}")
        return vals

    prim = table(f"PRIMARY: LB at {T:.0f} s (% of initial gap)", lambda s, c: pp(s, at(R[s][c]["log"], 5, T)))
    for t in (60, 180):
        table(f"LB at {t} s", lambda s, c, t=t: pp(s, at(R[s][c]["log"], 5, t)))
    table(f"LB-time AUC [0, {T:.0f} s]", lambda s, c: auc(R[s][c]["log"], T, L0[s], U0[s] - L0[s]))
    for k in (500, 1000, 2000):
        table(f"LB at {k} nodes", lambda s, c, k=k: pp(s, at(R[s][c]["log"], 0, k)))
    budget = {s: [row[4] for row in R[s][REF]["log"] if row[0] <= 1000][-1] for s in seeds}
    table(f"LB at {REF}'s LP iterations at 1,000 nodes", lambda s, c: pp(s, at(R[s][c]["log"], 4, budget[s])))
    table("nodes in 120 s", lambda s, c: at([[r[5], r[0]] + r[2:] for r in R[s][c]["log"]], 0, T), "{:7.0f}")
    table("seconds to 2,000 nodes", lambda s, c: first_t(R[s][c]["log"], 2000), "{:7.1f}")

    print(f"\n== cost (means) ==")
    for c in cfgs:
        rs = [R[s][c] for s in seeds]
        eff = np.mean([1000 * (first_t(R[s][c]["log"], 2000) - first_t(R[s][REF]["log"], 2000)) / 2000 for s in seeds])
        D = np.mean([max(x["prop_calls"], 1) for x in rs])
        pr = {k: np.mean([x["prof"].get(k, 0.0) for x in rs]) for k in ("enc_shallow", "obs_deep", "feat", "infer", "inc_infer", "tokens", "path")}
        deep = 1000 * np.mean([x["prop_time"] for x in rs]) / D
        print(f"  {c:6s} encoder {np.mean([x['encoder_calls'] for x in rs]):5.0f} calls {pr['enc_shallow']:5.1f} s | LP {np.mean([x['lp_time'] for x in rs]):5.1f} s "
              f"| deep path {deep:5.2f} ms/deep node | time-to-2,000 vs {REF} {eff:+6.2f} ms/node | cache peak "
              f"{np.mean([x['peak_state_mb'] for x in rs]):5.0f} MB | RSS {np.mean([x['peak_rss_mb'] for x in rs]):5.0f} MB")

    print("\n== pilot selection (pre-registered) ==")
    means = {c: float(np.mean(prim[c])) for c in cfgs}
    better = {c: v for c, v in means.items() if c != REF and v > means[REF]}
    sel = max(better or {c: v for c, v in means.items() if c != REF}, key=lambda c: means[c])
    print(f"  practical configuration: {sel} ({means[sel]:.3f} vs {REF} {means[REF]:.3f}); "
          f"{'beats' if sel in better else 'does NOT beat'} {REF} on the pilot mean")
    cd = max((c for c in cfgs if c.startswith("C-")), key=lambda c: means[c])
    d = cd.split("-")[1]
    print(f"  attribution depth (best C): d = {d}: " + ", ".join(
        f"C − {k} {np.mean(prim[cd] - prim[f'{k}-{d}']):+.3f} ({int((prim[cd] - prim[f'{k}-{d}'] > 0).sum())}/{int((prim[cd] - prim[f'{k}-{d}'] < 0).sum())})"
        for k in ("B", "D", "R", "A") if f"{k}-{d}" in cfgs))
    if n < 10:
        return
    # confirmation claims (pre-registered; anchor_solver_preregistration.md)
    print("\n== confirmation claims (pre-registered) ==")
    dd = prim[sel] - prim[REF]
    ok = dd.mean() > 0 and (dd > 0).sum() >= 7 and wilcoxon(dd).pvalue < 0.05
    print(f"  practical: {sel} − {REF} {dd.mean():+.3f} ({int((dd > 0).sum())}/{int((dd < 0).sum())}) "
          f"p {wilcoxon(dd).pvalue:.4f} → {'PASS' if ok else 'FAIL'} (needs mean > 0, ≥ 7/10, p < 0.05)")
    wm = True
    for k in ("B", "D", "R"):
        if f"{k}-{d}" not in cfgs:
            continue
        x = prim[cd] - prim[f"{k}-{d}"]
        p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        good = x.mean() > 0 and (x > 0).sum() >= 8
        wm &= good
        print(f"  world model: {cd} − {k}-{d} {x.mean():+.3f} ({int((x > 0).sum())}/{int((x < 0).sum())}) p {p:.4f} "
              f"→ {'pass' if good else 'fail'} (needs mean > 0, ≥ 8/10)")
    for kn in (500, 1000, 2000):
        x = np.array([pp(s, at(R[s][cd]["log"], 0, kn)) - pp(s, at(R[s][f"B-{d}"]["log"], 0, kn)) for s in seeds])
        wm &= x.mean() >= 0
        print(f"  matched nodes {kn}: {cd} − B-{d} {x.mean():+.3f} ({int((x > 0).sum())}/{int((x < 0).sum())}) "
              f"p {wilcoxon(x).pvalue if np.any(x != 0) else 1.0:.4f} → {'C ≥ B' if x.mean() >= 0 else 'C < B'}")
    print(f"  world-model claim: {'ESTABLISHED' if wm else 'NOT established'}")


if __name__ == "__main__":
    main(sys.argv[1])
