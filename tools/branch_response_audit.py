"""Offline pre-action target audit. Standard library only. No solver or model calls."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from heapq import heapify, heappop, heappush

DATA = Path(__file__).resolve().parents[1] / "results/latent_corr/neartie_medium.jsonl"


def pair(record):
    assert len(record) == 2 and all(s[3] == "ok" and s[0] > 0 for s in record)
    return tuple(s[0] for s in record)  # saved clipped upward, downward gains


def product(g):
    return g[0] * g[1]


def frontier(run, stats, n):
    # Child LPs are lazy. A processed node with two children gets ids
    # 2*n_at-1 and 2*n_at in these unpruned traces. Check before using.
    proc = {int(j): v for j, v in run["proc"].items()}
    assert sorted(p[0] for p in proc.values()) == list(range(1, 2001))
    assert run["nodes"] == len(proc)
    open_ids = set(range(2*n+1)) - {i for i, p in proc.items() if p[0] <= n}
    parents = {}
    for r in run["rows"]:
        t = r["n_at"]
        assert proc[r["node"]][0] == t and r["kids"] == [2*t-1, 2*t]
        if t <= n:
            for j in r["kids"]:
                if j in open_ids:
                    parents[j] = r
    assert len(parents) == len(open_ids) == n+1
    base = min(r["v0"] for r in parents.values())
    if n == 2000:
        assert abs(base - run["bound"]) < 1e-7
    distinct = {r["node"]: r for r in parents.values()}
    levels = defaultdict(list)
    costs = {}
    checks = []
    for i, r in distinct.items():
        g = [pair(r["h1"][str(j)]) for j in r["top"]]
        w = [min(x) for x in g]
        winner = max(range(5), key=lambda k: w[k])
        sb = max(range(5), key=lambda k: product(g[k]))
        for rule, gain in [("chosen",w[0]), ("SB5",w[sb]), ("best alternative",max(w[1:])),
                           ("best2",max(w[:2])), ("best5",w[winner])]:
            levels[rule].append(r["v0"] + gain)
        times = [sum(side[2] for side in r["h1"][str(j)]) for j in r["top"]]
        costs[i] = times[winner]
        checks.append((r["v0"], i, w, times, winner, sb))
    target = min(levels["best5"])
    assert target < run["obj"]
    # Advance the unchanged, unpruned A-3 frontier through saved node events.
    if n == 1500:
        heap = [(r["v0"], i) for i, r in parents.items()]
        heapify(heap)
        reached = False
        seconds = 0.0
        count = 0
        for child in run["rows"]:
            if child["n_at"] <= n:
                continue
            count += 1
            assert child["n_at"] == n+count
            value, i = heappop(heap)
            actual = child["node"]
            # Equal-priority siblings may be processed in either order.
            if i != actual:
                heap.remove((value, actual))
                heap.append((value, i))
                heapify(heap)
            seconds += proc[actual][2]
            for j in child["kids"]:
                heappush(heap, (child["v0"], j))
            if heap[0][0] >= target and not reached:
                reached = True
                stats["extra ordinary nodes to target"].append(child["n_at"] - n)
                stats["ordinary LP seconds to target"].append(seconds)
        assert count == 500
        assert abs(heap[0][0] - run["bound"]) < 1e-7
        # Frozen frontier at 1500. Replace remaining 500 LPs by prospective
        # paired checks, charging logged LP time in parent-bound order.
        stats["last 500 LP seconds"].append(seconds)
        stats["last 500 A3 lift"].append(run["bound"] - base)
        for mode in ["A", "SB5", "best", "all5", "best+1ms", "best+3ms"]:
            used, floor = 0.0, float("inf")
            for v, i, w, times, b, sb in sorted(checks):
                if v >= floor:
                    break
                j = {"A": 0, "SB5": sb}.get(mode, b)
                price = sum(times) if mode == "all5" else times[j]
                price += {"best+1ms": 0.001, "best+3ms": 0.003}.get(mode, 0.0)
                if used + price > seconds:
                    floor = v
                    break
                used += price
                floor = min(floor, v+w[j])
            stats[f"LP replay delta {mode}"].append(floor - run["bound"])
            stats[f"LP replay win {mode}"].append(floor > run["bound"]+1e-8)
        stats["target reached by 2000"].append(reached)
    needed = [i for i,r in distinct.items() if r["v0"] < target-1e-8]
    for rule, values in levels.items():
        stats[f"n{n} lift {rule}"].append(min(values) - base)
    stats[f"n{n} parents below target"].append(len(needed))
    stats[f"n{n} best split seconds"].append(sum(costs[i] for i in needed))


def audit(run):
    stats = defaultdict(list)
    for row in run["rows"]:
        ids = list(map(str, row["top"]))
        assert len(ids) == 5 and ids[0] == str(row["choice"])
        g = [pair(row["h1"][j]) for j in ids]
        p, w = list(map(product, g)), list(map(min, g))
        s = max(range(5), key=p.__getitem__)
        b = max(range(5), key=w.__getitem__)
        # How sensitive is the best SB choice to bounded per-side log errors?
        first, second = sorted(p, reverse=True)[:2]
        for factor in (1.05, 1.10, 1.20):
            stats[f"winner robust factor {factor}"].append(first > factor**4 * second)
        stats["SB5 differs from A"].append(s != 0)
        stats["min5 differs from SB5"].append(b != s)
        stats["product loss of min5 vs SB5"].append(1 - p[b]/p[s])
        stats["weak gain loss of SB5 vs min5"].append(1 - w[s]/w[b])
        stats["weak gain loss of A vs min5"].append(1 - w[0]/w[b])
        stats["min5 differs from A"].append(b != 0)
        stats["better weak gain off split"].append(max(w[1:]) > w[0] + 1e-8)
        stats["min5 raw proxy"].append(w[b])
        stats["A raw proxy"].append(w[0])
        stats["min5 excluding A raw proxy"].append(max(w[1:]))
        stats["floor or cap present"].append(any(
            val <= 1e-6 or (row["ub"] is not None and val >= row["ub"] - row["v0"])
            for gains in g for val in gains))
        for k in range(1, 6):
            stats[f"probe ms {k}"].append(1000 * sum(
                side[2] for j in ids[:k] for side in row["h1"][j]))
        if "sb_all" not in row:
            continue
        full = {j: pair(pr) for j, pr in row["sb_all"].items()}
        assert len(full) == row["nF"] and all(j in full for j in ids)
        best = max(map(product, full.values()))
        best_min = max(map(min, full.values()))
        for k in range(1, 6):
            pk = max(product(full[j]) for j in ids[:k])
            mk = max(min(full[j]) for j in ids[:k])
            stats[f"full SB regret {k}"].append(1 - pk/best)
            stats[f"full weak gain regret {k}"].append(1 - mk/best_min)
            stats[f"full SB hit {k}"].append(pk == best)
        for name, rule in (("up", lambda x: x[0]), ("down", lambda x: x[1]),
                           ("sum", sum), ("min", min)):
            j = max(ids, key=lambda j: rule(full[j]))
            stats[f"full SB regret ranking by {name}"].append(1 - product(full[j])/best)
    for n in (1500, 2000):
        frontier(run, stats, n)
    return stats


if __name__ == "__main__":
    with DATA.open() as stream:
        runs = [json.loads(line) for line in stream]
    assert not any(r["thread_violations"] for r in runs)
    assert len(runs) == len({r["sha"] for r in runs}) == 10
    assert {r["seed"] for r in runs} == set(range(750100, 750110))
    summaries = [audit(r) for r in runs]
    print("Means across instances. [min, max] are instance means, not confidence intervals.")
    for name in sorted(set().union(*summaries)):
        means = [mean(stats[name]) for stats in summaries if stats[name]]
        count = sum(len(stats[name]) for stats in summaries)
        print(f"{name:37} n={count:5d} {mean(means):9.5f} [{min(means):9.5f}, {max(means):9.5f}]")
