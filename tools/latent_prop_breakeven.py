"""Break-even extra cost per deep node from the controlled rerun (test 5b).

For each instance: take the hybrid's time-vs-node curve t0(n) as the base cost
and the arm's deterministic bound-vs-node curve LB_arm(n). With an extra cost of
c ms per node below the anchor, the arm reaches n(c) nodes by T, where
t0(n) + c·n = T. Break-even c* is where LB_arm(n(c*)) = LB_hybrid(T).

python tools/latent_prop_breakeven.py results/latent_corr/solver_medium_controlled.jsonl
"""
import json, sys
import numpy as np

R = {}
for l in open(sys.argv[1]):
    r = json.loads(l); R.setdefault(r["seed"], {})[r["arm"]] = r


def lb_at(log, col, x):
    v = log[0][1]
    for row in log:
        if row[col] <= x: v = row[1]
        else: break
    return v


def t_at(log, n):
    for row in log:
        if row[0] >= n: return row[5]


# T = 180 s omitted: the hybrid reaches more nodes than P4 ever logs, so LB_arm(n) is undefined there.
for T in (60, 120):
    print(f"T = {T} s: break-even extra ms per deep node (median over instances; mean) | measured extra")
    for arm in ("P2", "P3", "P4", "P5"):
        cs = []
        for s in sorted(R):
            p0, pa = R[s]["P0"]["log"], R[s][arm]["log"]
            target = lb_at(p0, 5, T)
            tn = np.array([[row[0], row[5]] for row in p0])
            def n_at(c):
                ok = tn[tn[:, 1] + c / 1000 * tn[:, 0] <= T]
                return ok[-1, 0] if len(ok) else 0
            lo, hi = 0.0, 200.0
            if lb_at(pa, 0, n_at(0)) <= target:
                cs.append(0.0); continue
            for _ in range(40):
                mid = (lo + hi) / 2
                if lb_at(pa, 0, n_at(mid)) > target: lo = mid
                else: hi = mid
            cs.append(lo)
        meas = np.mean([1000 * (R[s][arm]["prop_time"] + R[s][arm]["prof"].get("leafprob", 0) + R[s][arm]["prof"].get("zeros_deep", 0) * 0)
                        / max(R[s][arm]["prop_calls"], 1) for s in R])
        eff = np.mean([1000 * (t_at(R[s][arm]["log"], 2000) - t_at(R[s]["P0"]["log"], 2000)) / (2000 - 126) for s in R])
        print(f"  {arm}: {np.median(cs):5.1f} ({np.mean(cs):5.1f}), range {min(cs):.1f}-{max(cs):.1f} | "
              f"profiled deep-path {meas:5.1f} | effective (time to 2,000 nodes vs hybrid) {eff:5.1f}")
