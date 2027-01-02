"""Analysis for tools/revalidate_controlled.py (pre-registered in
results/latent_corr/revalidation_preregistration.md)."""
import json, sys
import numpy as np
from scipy.stats import wilcoxon

ARMS = ["pc0", "hyb6", "A3", "scip"]
TL = 300.0


def at_t(log, t, col):
    """Value of column col in the last log row with time <= t (None before the first row)."""
    v = None
    for row in log:
        if row[5] <= t + 1e-9:
            if row[col] is not None and np.isfinite(row[col]):
                v = row[col] if col != 1 else (row[col] if row[col] > -1e19 else None)
        else:
            break
    return v


def best_lb_t(log, t):
    """Best (max) certified LB by time t; B&B and SCIP bounds are monotone, max for safety."""
    vals = [row[1] for row in log if row[5] <= t + 1e-9 and row[1] is not None and row[1] > -1e19]
    return max(vals) if vals else None


def best_ub_t(log, t):
    vals = [row[2] for row in log if row[5] <= t + 1e-9 and row[2] is not None and np.isfinite(row[2])]
    return min(vals) if vals else None


def primal_integral(log, ustar, T):
    """∫0^T p(t) dt / T, p = 1 without an incumbent, else (UB − U*)/max(|UB|, |U*|)."""
    pts = sorted((row[5], row[2]) for row in log if row[2] is not None and np.isfinite(row[2]))
    tot, prev_t, prev_p, best = 0.0, 0.0, 1.0, np.inf
    for t, ub in pts:
        if t > T:
            break
        tot += prev_p * (t - prev_t)
        best = min(best, ub)
        prev_t, prev_p = t, (best - ustar) / max(abs(best), abs(ustar), 1e-10)
    tot += prev_p * (T - prev_t)
    return tot / T


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main(path):
    R = {}
    for l in open(path):
        r = json.loads(l)
        # termination state: the final certified bound / incumbent at the run's end, so a
        # time limit between trace events (SCIP node events, B&B trace points) is not lost
        if r["bound"] is not None:
            last_it = r["log"][-1][4] if r["log"] else 0
            r["log"].append([r["nodes"], r["bound"], r["obj"], None, last_it, min(r["wall"], TL)])
        R.setdefault(r["seed"], {})[r["arm"]] = r
    seeds = sorted(s for s in R if all(a in R[s] for a in ARMS))
    n = len(seeds)
    print(f"instances {seeds} (n = {n})")
    viol = [(s, a, R[s][a]["thread_violations"]) for s in seeds for a in ARMS if R[s][a]["thread_violations"]]
    print(f"thread violations: {viol or 'none'}; load1 before: "
          f"{min(R[s][a]['load1_before'] for s in seeds for a in ARMS):.2f}–{max(R[s][a]['load1_before'] for s in seeds for a in ARMS):.2f}")
    bad = [(s, a) for s in seeds for a in ARMS if R[s][a]["obj"] is not None and R[s][a]["bound"] > R[s][a]["obj"] + 1e-6]
    print(f"certification (LB ≤ incumbent): {'ok' if not bad else bad}; statuses "
          f"{ {a: sorted({R[s][a]['status'] for s in seeds}) for a in ARMS} }")
    L0 = {s: R[s]["pc0"]["log"][0][1] for s in seeds}
    US = {s: min(best_ub_t(R[s][a]["log"], TL) or np.inf for a in ARMS) for s in seeds}
    gc = lambda s, v: np.nan if v is None else 100 * (v - L0[s]) / (US[s] - L0[s])

    def table(name, f, fmt="{:8.3f}", refs=("pc0", "scip")):
        vals = {a: np.array([f(s, a) for s in seeds], float) for a in ARMS}
        print(f"\n== {name} ==")
        for a in ARMS:
            line = f"  {a:5s} " + fmt.format(np.nanmean(vals[a]))
            for ref in refs:
                if a == ref:
                    continue
                d = vals[a] - vals[ref]
                if np.all(np.isnan(d)):
                    continue
                p = wilcoxon(d[~np.isnan(d)]).pvalue if n >= 6 and np.any(d[~np.isnan(d)] != 0) else np.nan
                line += f" | vs {ref} {np.nanmean(d):+8.3f} ({int((d > 0).sum())}/{int((d < 0).sum())}) p {p:.4f}"
            print(line)
        return vals

    lb = {}
    for t in (60, 120, 300):
        lb[t] = table(f"LB @ {t} s (% gap closed; L0 = root LP, U* = best of all arms)", lambda s, a, t=t: gc(s, best_lb_t(R[s][a]["log"], t)))
    table("proven gap @ 300 s (%, lower is better)",
          lambda s, a: 100 * (R[s][a]["obj"] - best_lb_t(R[s][a]["log"], TL)) / abs(R[s][a]["obj"]) if R[s][a]["obj"] else np.nan)
    for t in (120, 300):
        table(f"primal gap @ {t} s (% vs U*, lower is better)",
              lambda s, a, t=t: (lambda u: np.nan if u is None else 100 * (u - US[s]) / abs(US[s]))(best_ub_t(R[s][a]["log"], t)))
    table("primal integral [0, 300 s] (lower is better)", lambda s, a: primal_integral(R[s][a]["log"], US[s], TL), "{:8.4f}")
    table("nodes", lambda s, a: R[s][a]["nodes"], "{:8.0f}")
    table("LB @ 1,000 nodes (% gap closed; B&B arms)",
          lambda s, a: np.nan if a == "scip" else gc(s, max([r[1] for r in R[s][a]["log"] if r[0] <= 1000])), refs=("pc0",))
    print("\n== cost ==")
    for a in ARMS:
        rs = [R[s][a] for s in seeds]
        print(f"  {a:5s} encoder calls {np.mean([r.get('encoder_calls', 0) for r in rs]):6.1f} | "
              f"encode {np.mean([r.get('encode_time', 0.0) for r in rs]):6.1f} s | LP {np.mean([r.get('lp_time', np.nan) for r in rs]):6.1f} s | "
              f"wall {np.mean([r['wall'] for r in rs]):6.1f} s | cpu {np.mean([r['cpu'] for r in rs]):6.1f} s | RSS {np.mean([r['peak_rss_mb'] for r in rs]):6.0f} MB")

    print("\n== pre-registered primary claims (LB @ 300 s, Holm over 4) ==")
    comps = [("A3", "pc0"), ("hyb6", "pc0"), ("A3", "scip"), ("hyb6", "scip")]
    ds = [lb[300][a] - lb[300][b] for a, b in comps]
    ps = np.array([wilcoxon(d).pvalue if np.any(d != 0) else 1.0 for d in ds])
    for (a, b), d, p, ph in zip(comps, ds, ps, holm(ps)):
        ok = d.mean() > 0 and (d > 0).sum() >= 7 and ph < 0.05
        print(f"  {a} − {b}: {d.mean():+.3f} ({int((d > 0).sum())}/{int((d < 0).sum())}) p {p:.4f} Holm {ph:.4f} → {'PASS' if ok else 'FAIL'}")
    print("  (120 s, reported alongside): " + "; ".join(
        f"{a} − {b} {np.mean(lb[120][a] - lb[120][b]):+.3f} ({int((lb[120][a] - lb[120][b] > 0).sum())}/{int((lb[120][a] - lb[120][b] < 0).sum())})"
        for a, b in comps))


if __name__ == "__main__":
    main(sys.argv[1])
