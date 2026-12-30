"""Post hoc gap-speed analysis for the controlled medium Set Cover panel."""
import json
import math
from pathlib import Path
from statistics import mean, median

DIR = Path(__file__).resolve().parents[1] / "results/latent_corr"
ARMS = ("scip", "pc0dive", "A3", "A3dive")
T = 300


def trace(r, ms_per_node=0.):
    # Same normalization for both solvers. Costs are positive and 0 is a valid LB.
    lo, hi, prev = 0., math.inf, 0.
    yield prev, lo, hi, 100.
    for n, lb, ub, _, _, t in r["log"]:
        t += n * ms_per_node / 1000
        assert t >= prev
        if t > T:
            break
        if lb is not None and math.isfinite(lb):
            lo = max(lb, lo)
        if ub is not None and math.isfinite(ub):
            hi = min(ub, hi)
        assert 0 < hi and lo <= hi + 1e-6
        yield t, lo, hi, 100 * max(0, 1 - lo / hi)
        prev = t


def hit(points, condition):
    return next((t for t, l, u, gap in points if condition(l, u, gap)), math.inf)


def integral(points):
    return sum((y[0] - x[0])*x[3] for x, y in
               zip(points, points[1:] + [(T,)])) / T


def load():
    panel = {}
    for f, arms in [("dive_medium", ARMS[1:]), ("revalidation_medium", ["scip"])]:
        with (DIR / (f + ".jsonl")).open() as rows:
            for r in map(json.loads, rows):
                a = r["arm"]
                if a not in arms:
                    continue
                assert not r["thread_violations"] and r["status"] == "timeout"
                assert a == "scip" or r["basis_mode"] == "parent"
                g = panel.setdefault(r["seed"], {})
                assert a not in g and r["wall"] >= T - 0.1
                g[a] = r
    assert sorted(panel) == list(range(750084, 750094))
    for g in panel.values():
        assert set(g) == set(ARMS) and len({r["sha"] for r in g.values()}) == 1
    return panel


def main():
    panel = load()
    runs = [{a: list(trace(g[a])) for a in ARMS} for g in panel.values()]
    print("Exploratory. Only events at t <= 300 s. Gap = 100*(U-L)/U.")
    for a in ARMS:
        tr = [g[a] for g in runs]
        area = list(map(integral, tr))
        print(f"{a:9} final mean gap {mean(x[-1][3] for x in tr):.3f}%, "
              f"time-mean gap {mean(area):.3f}%, "
              f"area wins vs SCIP {sum(x < integral(g['scip']) for x,g in zip(area,runs))}/10, "
              f"mean process peak RSS {mean(g[a]['peak_rss_mb'] for g in panel.values()):.0f} MiB")
        for threshold in (20, 18, 16, 15, 14, 12, 10):
            times = [hit(x, lambda l,u,gap: gap <= threshold) for x in tr]
            print(f"  {threshold}% reached {sum(map(math.isfinite,times)):2}/10, "
                  f"mean capped seconds {mean(min(T,t) for t in times):6.2f}")
    print("A3dive frozen decisions, no improvement, delay per processed node.")
    for ms in (0.25, 0.5, 1, 2, 3, 5):
        later = [list(trace(g["A3dive"], ms)) for g in panel.values()]
        change = [integral(x) - integral(g["A3dive"]) for x, g in zip(later, runs)]
        print(f"{ms:4.2f} ms/node: time-mean gap penalty {mean(change):.4f} pp, "
              f"range [{min(change):.4f}, {max(change):.4f}]")
    print("A3dive seconds to each instance's own SCIP final returned targets.")
    print("Seed      gap     LB     UB   both   SCIP gap   A3dive gap")
    rows = []
    paired = []
    for (s, g), traces in zip(panel.items(), runs):
        r = g["scip"]
        l0, u0 = r["bound"], r["obj"]
        gap0 = 100 * (1 - l0/u0)
        p = traces["A3dive"]
        t = [hit(p, cond) for cond in (
            lambda l,u,gap: gap <= gap0,
            lambda l,u,gap: l >= l0,
            lambda l,u,gap: u <= u0,
            lambda l,u,gap: l >= l0 and u <= u0)]
        rows.append(t)
        scip_hit = hit(traces["scip"], lambda l,u,gap: gap <= gap0 + 1e-8)
        paired.append((t[0], scip_hit))
        print(s, *(f"{x:6.2f}" for x in t), f"{gap0:9.3f} {p[-1][3]:9.3f}")
    both = [(x,y) for x,y in paired if math.isfinite(x) and math.isfinite(y)]
    print("SCIP returned gap visible within strict horizon in", len(both), "SCIP logs")
    if both:
        print("paired medians to that gap in visible cases (A3dive, SCIP)",
              *(round(median(v), 2) for v in zip(*both)))
    for key, vals in zip(["gap", "LB", "UB", "both"], zip(*rows)):
        print(key, "hits", sum(map(math.isfinite, vals)), "median capped s",
              round(median(min(T, v) for v in vals), 2))


if __name__ == "__main__":
    main()
