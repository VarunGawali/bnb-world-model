"""Read-only bounds on top-five reranking benefit in job 016, equal instance weights."""
import json
from pathlib import Path
from statistics import mean

for tier in ("easy", "medium"):
    data = json.loads(Path(f"results/jobs/016-v3-eval/sb_eval/{tier}.json").read_text())
    assert data["metric_order"] == ["acc1", "acc5", "spearman", "loss"]
    groups = [i["nodes"] for i in data["instances"]]
    nodes = sum(groups, [])
    print(tier, len(groups), len(nodes), "infeasible probes", sum(n["infeasible"] for n in nodes))
    for scope, limit in (("all", None), ("hybrid depth", 3 if tier == "easy" else 6)):
        subset = [[n for n in g if limit is None or n["depth"] <= limit] for g in groups]
        assert all(subset)
        def average(f):
            return mean(mean(f(n) for n in group) for group in subset)
        def metric(n):
            return n["metrics"]["v3/phase1_best"]
        # Exact reranking eliminates all loss whenever a winner is in the top five.
        # On a miss, the current pick is still available, so loss cannot increase.
        loss = average(lambda n: metric(n)[3])
        floor = average(lambda n: metric(n)[1] * metric(n)[3])
        print(scope, sum(map(len, subset)), "mean candidates", average(lambda n: n["candidates"]),
              "loss", loss, "recoverable at least", floor, "at most residual", loss - floor)
