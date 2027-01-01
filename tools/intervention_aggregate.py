"""Complete enumeration on two restricted row pools. No claim about full CG."""

from itertools import combinations
import json
from tools.intervention_screen import instance, instance_hash, np, build, solve, apply


def best_cuts(A, x, pool, q):
    # q+1 unit weights with denominator q give ceil(degree/q).
    # Charge only fractional/positive support for screening, retaining exact rows.
    idx = np.flatnonzero(x > 0)
    S = A[:, idx].astype(np.uint8)
    assert x.min() > -1e-7
    candidates = []
    for selection in combinations(pool, q + 1):
        mask = S[list(selection)].sum(axis=0, dtype=np.uint8)
        violation = 2 - ((mask + q - 1) // q) @ x[idx]
        if violation > 1e-6:
            candidates.append((violation, selection))
    cuts = []
    for _, rows in sorted(candidates, reverse=True)[:8]:
        w = np.ceil(A[list(rows)].sum(axis=0) / q)
        assert 2 - w @ x > 1e-6
        cuts.append((w, 2))
    return len(candidates), cuts


def screen(tier, seed):
    A, b, c = instance(tier, seed, 0)
    h = build(A, c)
    parent, _ = solve(h)
    sol = h.getSolution()
    x = np.asarray(sol.col_value)
    v = h.getObjectiveValue()
    tight = np.flatnonzero(abs(np.asarray(sol.row_value) - 1) < 1e-7)
    rng = np.random.default_rng(seed)
    support = np.argsort(abs(x - 0.5), kind="stable")[:6]
    records = []
    for j in support:
        incident = tight[A[tight, j] > 0]
        # Shared core of 10 tight rows around a fractional column.
        # Mix in six complementary tight rows with highest total LP overlap.
        degree = min(len(incident), 10)
        core = rng.choice(incident, degree, replace=False)
        overlap = A @ (x * A[core].sum(axis=0))
        remaining = np.setdiff1d(tight, core)
        extra = remaining[np.argsort(-overlap[remaining], kind="stable")[: 16 - degree]]
        pools = {
            "overlap": np.r_[core, extra],
            "random": rng.choice(tight, 16, replace=False),
        }
        for key, pool in pools.items():
            assert len(set(pool)) == 16
            for q in [2, 3, 4, 5]:
                count, cuts = best_cuts(A, x, pool, q)
                gain = apply(h, parent, cuts) - v if cuts else 0
                records.append(dict(j=int(j), pool=key, q=q, violated=count, gain=gain))
    return dict(seed=seed, tier=tier, hash=instance_hash(A, b, c), records=records)


if __name__ == "__main__":
    for tier in ["medium", "hard"]:
        for seed in range(1600, 1605):
            print(json.dumps(screen(tier, seed)), flush=True)
