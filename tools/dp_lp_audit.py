"""Descriptive paired timing audit, standard library only. No new solves."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path("results/interventions")


def load(name):
    groups = defaultdict(dict)
    with (ROOT / name).open() as file:
        for r in map(json.loads, file):
            if r["arm"] not in ("A3", "DP", "DPfast"):
                continue
            group = groups[r["seed"]]
            if (r["arm"] in group or r["thread_violations"] or r["basis_mode"] != "parent"
                    or r["nodes"] != 2000 or r["bound"] > r["obj"] + 1e-6
                    or [x[0] for x in r["log"]] != list(range(2001))):
                raise ValueError((name, r["seed"], r["arm"]))
            group[r["arm"]] = r
    return groups


def audit():
    old = load("dp_confirm.jsonl")
    new = load("dp_fast_replay.jsonl")
    if set(old) != set(new) or len(new) != 8:
        raise ValueError("Incomplete panel")
    data = defaultdict(list)
    print("seed   iters_delta  LP_delta_s volume_s residual_s  LP_delta_fast_vs_DP_s")
    for seed in sorted(new):
        a, d, f = (new[seed][x] for x in ("A3", "DP", "DPfast"))
        prev = old[seed]
        if len({r["sha"] for r in [a, d, f, *prev.values()]}) != 1:
            raise ValueError("Instance mismatch")
        for ref, other in [(d, f), (prev["A3"], a), (prev["DP"], d)]:
            if [v[:5] for v in ref["log"]] != [v[:5] for v in other["log"]]:
                raise ValueError(("trace mismatch", seed, other["arm"]))
        ia, ib = (r["log"][-1][4] for r in (a, f))
        lp = f["lp_time"] - a["lp_time"]
        volume = (ib / ia - 1) * a["lp_time"]
        same = f["lp_time"] - d["lp_time"]
        wall = f["wall"] - a["wall"]
        rerank = f["rerank"]["rerank_time"]
        print(f"{seed} {ib-ia:11d} {lp:11.3f} {volume:8.3f} {lp-volume:10.3f} {same:17.3f}")
        for key, val in (
            ("wall s", wall), ("rerank s", rerank), ("LP s", lp),
            ("other s", wall-rerank-lp), ("iteration volume s at A3 rate", volume),
            ("LP residual s", lp-volume), ("abs LP delta s", abs(lp)),
            ("same trace abs LP delta s, fast vs DP", abs(same)),
            ("same arm abs LP delta s, A3 vs original", abs(a["lp_time"]-prev["A3"]["lp_time"])),
            ("same arm abs LP delta s, DP vs original", abs(d["lp_time"]-prev["DP"]["lp_time"])),
        ):
            data[key].append(val)
        # Common fixed times must precede both trace endpoints.
        denom = min(a["obj"], d["obj"], f["obj"]) - a["log"][0][1]
        for t in (15, 20, 25, 30):
            def bound(r):
                if t > r["log"][-1][5]:
                    raise ValueError("Truncated trace")
                return next(x[1] for x in reversed(r["log"]) if x[5] <= t)
            data[f"delta pp at {t}s"].append(100*(bound(f)-bound(a))/denom)
    print("DPfast minus A3 unless specified. Absolute controls are unsigned.")
    for key, xs in data.items():
        print(f"{key:40s} mean {mean(xs):+.4f} median {median(xs):+.4f}",
              "" if "abs" in key else f" positive {sum(x>0 for x in xs)}/8", sep="")
    lp = data["LP s"]
    loo = [(sum(lp)-x)/7 for x in lp]
    print(f"LP mean leaving one instance out [{min(loo):+.4f}, {max(loo):+.4f}] s")


if __name__ == "__main__":
    audit()
