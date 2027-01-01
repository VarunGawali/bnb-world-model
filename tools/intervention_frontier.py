"""Compare 4 split-cut rounds with 4 best-bound expansions on the same root LPs."""

import json
from tools.intervention_screen import (
    np,
    build,
    solve,
    split,
    require,
    hs,
    B,
    instance,
    instance_hash,
)


def compare(tier, seed):
    A, b, c = instance(tier, seed, 0)
    M = A.astype(np.int64)
    data = dict(tier=tier, seed=seed, hash=instance_hash(A, b, c))
    for mode in ["search", "cuts"]:
        h = build(A, c)
        basis, _ = solve(h)
        data["root"] = h.getObjectiveValue()
        frontier = [(data["root"], [], basis, h.getSolution().col_value)]
        trace, prior = [], []
        for step in range(4):
            frontier.sort(key=lambda t: t[0])
            v, path, parent, x = frontier.pop(0)
            j = int(np.argmin(abs(np.array(x) - 0.5)))
            assert 1e-6 < x[j] < 1 - 1e-6
            work, prices, children = [], [], []
            for d in [0, 1]:
                for k, value in path + [(j, d)]:
                    require(h.changeColBounds(k, value, value))
                child, bill = solve(h, parent)
                work.append(bill[0])
                sol = h.getSolution()
                prices.append(sol.row_dual)
                children.append(h.getObjectiveValue())
                if mode == "search":
                    frontier.append(
                        (children[-1], path + [(j, d)], child, sol.col_value)
                    )
                for k, _ in path + [(j, d)]:
                    require(h.changeColBounds(k, 0, 1))
            if mode == "cuts":
                w, rhs = split(M, c, j, np.asarray(prices), prior)
                prior.append((w, rhs))
                I = np.flatnonzero(w)
                require(h.addRow(rhs / 1e6, hs.kHighsInf, len(I), I, w[I] / 1e6))
                ext = hs.HighsBasis()
                ext.col_status = parent.col_status
                ext.row_status = parent.row_status + [B]
                updated, bill = solve(h, ext)
                work.append(bill[0])
                new = h.getObjectiveValue()
                assert v - 1e-6 <= new <= min(children) + 1e-6
                frontier.append((new, [], updated, h.getSolution().col_value))
            trace.append(
                dict(
                    j=j,
                    bound=min(t[0] for t in frontier),
                    children=children,
                    iters=work,
                )
            )
        data[mode] = trace
    return data


if __name__ == "__main__":
    for tier in ["medium", "hard"]:
        for seed in range(1600, 1605):
            print(json.dumps(compare(tier, seed)), flush=True)
