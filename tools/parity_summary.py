"""Read the recorded development screens without running an LP."""

import json
from statistics import mean
from pathlib import Path


def load(name):
    path = Path("results/interventions") / (name + ".jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {(r["tier"], r["seed"]): r for r in rows}
    assert len(rows) == len(result) == 10
    return result


def main():
    P, C, F = map(load, ("parity_inference", "cover_inference", "frontier"))
    for k, row in P.items():
        assert row["hash"] == C[k]["hash"] == F[k]["hash"]
    for tier in ("medium", "hard"):
        a = [r for r in P.values() if r["tier"] == tier]
        print(tier, "means for", len(a), "roots")
        for k in [
            "mip",
            "best",
            "upper",
            "rows",
            "nnz",
            "count",
            "best_gap",
            "top10_gap",
            "all_gap",
            "support",
            "support_in_top10",
        ]:
            print(k, round(mean(r[k] for r in a), 6))
        print("tight within 1e-6", sum(abs(r["upper"] - r["best"]) < 1e-6 for r in a))
        for k in ("original", "recursive"):
            print(
                k,
                [round(mean(r[k][i]["gap"] for r in a), 5) for i in range(5)],
                "final support",
                mean(r[k][-1]["active"] for r in a),
                "main pool LP iterations",
                mean(sum(z["iters"] for z in r[k]) for r in a),
            )
        for k in ("random", "conflict"):
            print(
                k,
                "positive blocks",
                sum(r[k]["positive"] for r in C.values() if r["tier"] == tier),
            )


if __name__ == "__main__":
    main()
