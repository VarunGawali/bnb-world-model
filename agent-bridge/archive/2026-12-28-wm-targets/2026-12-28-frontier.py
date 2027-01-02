"""Post-hoc trace audit. Run with Python 3 from repository root. No solver calls."""
import json
from statistics import mean, geometric_mean
from collections import defaultdict

rows = defaultdict(dict)
for line in open("results/trackb_pilot/medium_dev.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["row"] not in {"tbm_v3","tbm_rtop5a","tbm_rtop5b","tbm_sb","tbm_sbmin","tbm_2step","tbm_lds"}:
        continue  # freeze original panel if a follow-up is appended
    assert not r["error"] and r["nodes"] == 2000
    assert r["row"] not in rows[r["seed"]]
    rows[r["seed"]][r["row"]] = r
    assert all(open_count == n + 1 for _, n, _, _, open_count in r["trace"])
    assert all(a[1] <= b[1] and a[3] <= b[3] + 1e-8
               for a, b in zip(r["trace"], r["trace"][1:]))
assert len(rows) == 20
arms = sorted(next(iter(rows.values())))
assert len(arms) == 7
base = "tbm_v3"
for group in rows.values():
    assert sorted(group) == arms
    assert len({r["instance_sha"] for r in group.values()}) == 1
    assert len({tuple(r["trace"][0][2:4]) for r in group.values()}) == 1

def crossing(r, target):
    # First actual crossing is after last subthreshold checkpoint, at or before first hit.
    last = 0
    for t, n, _, v, _ in r["trace"]:
        if v >= target:
            return last + 1, n, t
        last = n
    raise ValueError("right-censored")

print("pairs", len(rows), "runs", len(rows)*len(arms))
for k in ("wall_time", "lp_time", "model_time"):
    print("mean", k, mean(g[base][k] for g in rows.values()))
for fraction in (.10, .15, .20):
    data = defaultdict(list)
    for g in rows.values():
        _, _, u, l, _ = g[base]["trace"][0]
        obs = {a: crossing(g[a], l + fraction*(u-l)) for a in arms}
        left, right, t = obs[base]
        for a, (lo, hi, when) in obs.items():
            data[a].append((hi, lo/right, hi/left, hi/right, hi < left, lo > right, when/t))
    print("fraction", fraction, "mean first recorded N | geometric N ratio [sampling bounds] | strict W/L | geometric recorded time ratio")
    for a in arms:
        n, lower, upper, point, wins, losses, elapsed = zip(*data[a])
        gm = geometric_mean
        print(a, "%.1f %.3f [%.3f, %.3f] %d/%d %.3f" %
              (mean(n), gm(point), gm(lower) if a != base else 1,
               gm(upper) if a != base else 1, sum(wins), sum(losses), gm(elapsed)))

for arm in arms:
    records = [g[arm]["diagnostics"] for g in rows.values()]
    print(arm, "mean probes, ordinary LP iterations, rerank seconds",
          *(mean(d.get(k, 0) for d in records)
            for k in ("spec_lp", "lp_iters_total", "rerank_time")))

# Retrospective portfolio upper envelope for the old solver only.
old = json.load(open("results/zerohalf_e2e_fast/medium.json", encoding="utf-8"))
gaps = defaultdict(dict)
for r in old["records"]:
    gaps[r["seed"], r["idx"]][r["row"]] = 100 * r["gap"]
assert len(gaps) == 15 and all(set(g) == set(old["args"]["rows"]) for g in gaps.values())
print("historical medium mean gap, percentage points")
for a in old["args"]["rows"]:
    print(a, mean(g[a] for g in gaps.values()))
print("best per instance", mean(min(g.values()) for g in gaps.values()))

hist = {"main", "cold", "warm", "alt", "probe"}
for tier in ("easy", "medium"):
    panel = json.load(open(f"results/ambiguity/{tier}.json", encoding="utf-8"))["items"]
    assert len(panel) == 200 and all(len(it["pairs"]) == 28 for it in panel)
    print(tier, "all-pairs primal disagreements",
          sum(any(not pair["x_same"] for pair in it["pairs"].values()) for it in panel))
    for label in ("top1_same", "sb_same"):
        changed = [it for it in panel if any(not v[label] for key, v in it["pairs"].items()
                                               if set(key.split("|")) <= hist)]
        print(tier, label, "interventions with a history disagreement", len(changed),
              "of", len(panel), "affected instances", len({it["seed"] for it in changed}))
