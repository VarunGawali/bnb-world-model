"""Descriptive sensitivity audit. From repo root, Python 3, no dependencies."""
import json
from random import Random
from statistics import mean, median


def read(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def closure(row, lb):
    root = row["log"][0][1]
    upper = next(x[2] for x in row["log"] if x[2] is not None)
    return 100 * (lb - root) / (upper - root)


def last(row, col, budget):
    return next(t for t in reversed(row["log"]) if t[col] <= budget)


def paired(label, differences):
    rng = Random(29)
    boot = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    print(f"{label} mean {mean(differences):+.4f} pp, range "
          f"[{min(differences):+.4f},{max(differences):+.4f}], "
          f"wins {sum(d > 0 for d in differences)}/{len(differences)}, "
          f"bootstrap [{boot[249]:+.4f},{boot[9749]:+.4f}]")


def endpoint(row, col, budget):
    assert row["log"][-1][col] >= budget
    return closure(row, last(row, col, budget)[1])


def compare(rows, x, y, col, budget):
    assert len(rows) == 10
    for arms in rows.values():
        assert len({r["sha"] for r in arms.values()}) == 1
        assert len({tuple(r["log"][0][1:3]) for r in arms.values()}) == 1
    paired(f"{x}-{y} at {budget}", [
        endpoint(v[x], col, budget) - endpoint(v[y], col, budget)
        for _, v in sorted(rows.items())])


macro = {}
for r in read("results/macro_action/medium.jsonl"):
    if r["spec"][0] == "fixed":
        macro.setdefault(r["seed"], {})[r["spec"][1]] = r
compare(macro, "P4", "P3", 0, 1000)

confirm = {}
for r in read("results/latent_corr/anchor_solver_confirm.jsonl"):
    assert not r["thread_violations"]
    confirm.setdefault(r["seed"], {})[r["kind"]] = r
for col, budget in [(0, 2000), (5, 120)]:
    for pair in [("A", "hyb"), ("C", "A"), ("C", "B"), ("C", "R")]:
        compare(confirm, *pair, col, budget)

# Optimistic time allowance if a constant uplift applied at each retained
# checkpoint on an otherwise unchanged A-3 trajectory. No probe time deducted.
for gain in (0.25, 0.5, 1.0):
    allowed = []
    for arms in confirm.values():
        r = arms["A"]
        target = endpoint(r, 5, 120) - gain
        hit = next(t for t in r["log"] if closure(r, t[1]) >= target)
        assert hit[0] > 0
        allowed.append((120 - hit[5]) * 1000 / hit[0])
    print(f"{gain} pp assumed uplift: ms per processed node at parity, "
          f"median {median(allowed):.2f}, range {min(allowed):.2f} to {max(allowed):.2f}")
