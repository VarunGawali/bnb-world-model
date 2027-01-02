"""Small objective-directed cover proofs. PYTHONPATH=. python tools/cover_inference.py"""

from functools import lru_cache
import json
from pathlib import Path
from tools.intervention_screen import build, solve, instance, instance_hash, np, apply


def proof(M, p, r):
    """Exact integer cover cost on selected original rows, using price weights p and column costs r."""
    m, n = M.shape
    assert 1 <= m <= 18 and np.all(p >= 0) and np.all(r >= 0)
    w = p @ M + r
    # With nonnegative costs one representative per distinct coverage mask suffices.
    masks = (1 << np.arange(m)) @ M
    rep = {}
    for mask, weight in zip(masks.tolist(), w.tolist()):
        if mask and (mask not in rep or weight < rep[mask]):
            rep[mask] = weight
    choices = [
        [(mask, cost) for mask, cost in rep.items() if mask & (1 << i)]
        for i in range(m)
    ]

    @lru_cache(None)
    def opt(left):
        if not left:
            return 0
        i = (left & -left).bit_length() - 1
        return min(cost + opt(left & ~mask) for mask, cost in choices[i])

    rhs = opt((1 << m) - 1)
    opt.cache_clear()
    return np.minimum(w, rhs), rhs


def run(ref):
    tier, seed = ref["tier"], ref["seed"]
    A, b, c = instance(tier, seed, 0)
    h = build(A, c)
    root, _ = solve(h)
    sol = h.getSolution()
    v = h.getObjectiveValue()
    assert abs(v - ref["L0"]) < 1e-6
    x = np.array(sol.col_value)
    y = np.maximum(0, np.array(sol.row_dual))
    r = np.maximum(0, c - y @ A)
    scale = 1000000
    p = np.floor(y * scale).astype(np.int64)
    t = np.floor(r * scale).astype(np.int64)
    avail = np.flatnonzero(p > 0)
    Z = A[:, t == 0].astype(np.int64)
    # Seek a row i that cannot be met exactly once using zero-cost columns
    # without covering another selected row. Include their strongest competitors.
    order = avail[np.argsort(Z[avail].sum(axis=1), kind="stable")]
    out = dict(tier=tier, seed=seed, hash=instance_hash(A, b, c))
    rng = np.random.default_rng(seed)
    for name in ["random", "conflict"]:
        cuts = []
        positive = 0
        deltas = []
        for i in order[:24]:
            if name == "random":
                S = rng.choice(avail, 14, replace=False)
            else:
                S = [i]
                # Keep selecting rows that block remaining zero-cost singleton options.
                cover = Z[i].copy()
                for step in range(13):
                    unresolved = (cover == 1).astype(float)
                    scores = (Z[avail] @ unresolved) * (1 + p[avail] / p.max())
                    scores[np.isin(avail, S)] = -1
                    S.append(avail[np.argmax(scores)])
                    cover += Z[S[-1]]
            M = A[S].astype(np.int64)
            w, rhs = proof(M, p[S], t * (M.sum(axis=0) > 0))
            delta = rhs - int(p[S].sum())
            assert delta >= 0
            deltas.append(delta / scale)
            if delta > 0:
                positive += 1
                cuts.append((w / scale, rhs / scale))
        lift = apply(h, root, cuts) - v if cuts else 0
        assert lift >= max(deltas) - 1e-5 and lift <= ref["U"] - v + 1e-6
        out[name] = dict(
            positive=positive,
            max_delta=max(deltas),
            lift=lift,
            gap=100 * lift / (ref["U"] - v),
        )
    return out


if __name__ == "__main__":
    for record in map(
        json.loads,
        Path("results/interventions/cg_headroom.jsonl").read_text().splitlines(),
    ):
        print(json.dumps(run(record)), flush=True)
