"""Sensitivity of LP work to reverting random balanced status pairs, never used to prune."""

import json
from tools.intervention_screen import (
    build,
    solve,
    instance,
    instance_hash,
    require,
    hs,
    B,
    np,
    runtime_info,
    check,
)


def revert(base, target, j, k, rng):
    before = base.col_status + base.row_status
    after = target.col_status + target.row_status
    entering = [i for i, (a, b) in enumerate(zip(before, after)) if a != B and b == B]
    leaving = [
        i for i, (a, b) in enumerate(zip(before, after)) if a == B and b != B and i != j
    ]
    if min(len(entering), len(leaving)) < k:
        return None
    for group in [entering, leaving]:
        for i in rng.choice(group, k, replace=False):
            after[i] = before[i]
    result = hs.HighsBasis()
    result.col_status = after[: len(base.col_status)]
    result.row_status = after[len(base.col_status) :]
    return result


def screen(tier, seed):
    A, b, c = instance(tier, seed, 0)
    h = build(A, c)
    parent, _ = solve(h)
    x = np.array(h.getSolution().col_value)
    info = runtime_info(h)
    assert not check(info)
    rng = np.random.default_rng(seed)
    actions = []
    for j in np.argsort(abs(x - 0.5), kind="stable")[:6]:
        j = int(j)
        for d in (0, 1):
            require(h.changeColBounds(j, d, d))
            solve(h, parent)
            v = h.getObjectiveValue()
            prefix, bill = solve(h, parent, 32)
            assert bill[0] == 32
            bases = {"parent": parent, "prefix": prefix}
            for k in [1, 2, 5]:
                bases[str(k)] = revert(parent, prefix, j, k, rng)
            bills = {}
            for name in rng.permutation(list(bases)).tolist():
                if bases[name] is None:
                    bills[name] = None
                    continue
                _, bills[name] = solve(h, bases[name])
                assert abs(h.getObjectiveValue() - v) < 1e-6
            actions.append(dict(j=j, d=d, work=bills))
        require(h.changeColBounds(j, 0, 1))
    return dict(
        seed=seed, tier=tier, hash=instance_hash(A, b, c), threads=info, actions=actions
    )


if __name__ == "__main__":
    for tier in ["medium", "hard"]:
        for seed in range(1600, 1605):
            print(json.dumps(screen(tier, seed)), flush=True)
