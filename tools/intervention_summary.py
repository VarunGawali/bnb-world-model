"""Summarise the intervention screens, with all gains in raw objective units."""

import json
from pathlib import Path
from statistics import mean, median


def load(name):
    records = [
        json.loads(s)
        for s in (Path("results/interventions") / name).read_text().splitlines()
    ]
    result = {(r["tier"], r["seed"]): r for r in records}
    assert len(records) == len(result) == 10
    return result


def report():
    a, b = load("roots.jsonl"), load("frontier.jsonl")
    assert set(a) == set(b)
    for k in a:
        assert a[k]["hash"] == b[k]["hash"] and abs(a[k]["root"] - b[k]["root"]) < 1e-7
        assert a[k]["splits"][0]["j"] == b[k]["cuts"][0]["j"]
        assert abs(a[k]["splits"][0]["single"] - b[k]["cuts"][0]["bound"]) < 1e-7
    for tier in ["medium", "hard"]:
        roots = [v for k, v in a.items() if k[0] == tier]
        runs = [v for k, v in b.items() if k[0] == tier]
        print(tier, "mean lift, 5 roots")
        pools = load("aggregate.jsonl")
        for k, row in pools.items():
            assert row["hash"] == a[k]["hash"] and len(row["records"]) == 48
        for pool in ["overlap", "random"]:
            for q in range(2, 6):
                groups = [
                    [s for s in row["records"] if s["pool"] == pool and s["q"] == q]
                    for k, row in pools.items()
                    if k[0] == tier
                ]
                print(
                    pool,
                    q,
                    "violations incl repeats",
                    sum(s["violated"] for g in groups for s in g),
                    "mean best pool lift",
                    round(mean(max(s["gain"] for s in g) for g in groups), 6),
                )
        for metric in ["first", "best", "batch"]:

            def gain(v):
                if metric == "batch":
                    return v["batch"] - v["root"]
                values = [s["single"] - v["root"] for s in v["splits"]]
                return max(values) if metric == "best" else values[0]

            print(metric, round(mean(map(gain, roots)), 5))
        pairs = [s for v in roots for s in v["splits"]]
        print(
            "mean nnz",
            mean(s["nnz"] for s in pairs),
            "max weaker-child shortfall",
            max(min(s["child"]) - s["single"] for s in pairs),
        )
        for mode in ["search", "cuts"]:
            print(
                mode,
                "mean lift by round",
                [
                    round(mean(r[mode][i]["bound"] - r["root"] for r in runs), 5)
                    for i in range(4)
                ],
                "mean total iters",
                mean(sum(sum(t["iters"]) for t in r[mode]) for r in runs),
            )
        print(
            "cut wins",
            sum(r["cuts"][-1]["bound"] > r["search"][-1]["bound"] for r in runs),
        )
        work = [w for s in pairs for w in s["work"]]
        print(
            "60 children: mean iterations, mean ms, median paired ms saved vs parent, time wins"
        )
        for key in ["parent", "dantzig", "devex", "8", "32", "final"]:
            saves = [w["parent"][1] - w[key][1] for w in work]
            print(
                key,
                *(round(mean(w[key][i] for w in work), 3) for i in [0, 1]),
                round(median(saves), 3),
                sum(t > 0 for t in saves),
            )
        print(
            "perfect edge choice mean iters",
            mean(min(w[k][0] for k in ["parent", "devex", "dantzig"]) for w in work),
        )
        corrupted = load("damage.jsonl")
        actions = []
        for k, r in corrupted.items():
            if k[0] != tier:
                continue
            assert a[k]["hash"] == r["hash"]
            for item, (s, d) in zip(
                r["actions"],
                [(s, d) for s in a[k]["splits"] for d in [0, 1]],
                strict=True,
            ):
                assert (item["j"], item["d"]) == (s["j"], d)
                assert item["work"]["parent"][0] == s["work"][d]["parent"][0]
                actions.append(item["work"])
        print(
            "sensitivity: count, mean iterations, median ms saved, time wins, mean ms saved, roots ahead"
        )
        for name in ["parent", "prefix", "1", "2", "5"]:
            used = [w for w in actions if w[name] is not None]
            gain = [w["parent"][1] - w[name][1] for w in used]
            print(
                name,
                len(used),
                round(mean(w[name][0] for w in used), 2),
                round(median(gain), 3),
                sum(x > 0 for x in gain),
                round(mean(gain), 3),
                sum(
                    mean(
                        w["parent"][1] - w[name][1]
                        for w in (a["work"] for a in r["actions"])
                        if w[name] is not None
                    )
                    > 0
                    for k, r in corrupted.items()
                    if k[0] == tier
                ),
            )


if __name__ == "__main__":
    report()
