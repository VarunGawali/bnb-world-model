"""Timing sensitivity from existing runs, or audit a paired rerun."""

import argparse
import json
from statistics import mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument(
        "--paired", action="store_true", help="Require DPfast, DP and A3 on each seed"
    )
    args = parser.parse_args()
    runs = {}
    with open(args.file) as fp:
        for r in map(json.loads, fp):
            group = runs.setdefault(r["seed"], {})
            if r["arm"] in group:
                raise ValueError("duplicate arm")
            group[r["arm"]] = r
    if not runs:
        raise ValueError("empty results")
    rows = []
    for seed, group in sorted(runs.items()):
        a, d = group["A3"], group["DP"]
        f = group["DPfast"] if args.paired else d
        if len({r["sha"] for r in group.values()}) != 1 or any(
            r["thread_violations"] for r in group.values()
        ):
            raise ValueError(f"instance/thread mismatch on {seed}")
        if any(r["nodes"] != 2000 for r in (a, d, f)):
            raise ValueError("need complete 2000-node runs")
        for r in (a, d, f):
            if r["bound"] > r["obj"] + 1e-6 or r["basis_mode"] != "parent":
                raise ValueError(f"bound or basis mode on {seed}")
            if [x[0] for x in r["log"]] != list(range(2001)):
                raise ValueError(f"missing node log on {seed}")
        if args.paired:
            if [x[:5] for x in d["log"]] != [x[:5] for x in f["log"]]:
                raise ValueError(f"trajectory mismatch on {seed}")
            for k in ("rerank_nodes", "rerank_changed"):
                if d["rerank"][k] != f["rerank"][k]:
                    raise ValueError(k)
            print(
                seed,
                "ms per deep node (ref, native), LP seconds (A3, ref, native)",
                *[
                    round(
                        1000 * r["rerank"]["rerank_time"] / r["rerank"]["rerank_nodes"],
                        4,
                    )
                    for r in (d, f)
                ],
                *[round(r["lp_time"], 3) for r in (a, d, f)],
            )
        l0 = a["log"][0][1]
        denom = min(r["obj"] for r in group.values() if r["obj"] is not None) - l0
        t = a["log"][-1][5]

        def delta(extra):
            # Credit ALL rerank time in advance for the optimistic historical bound.
            best = max(row[1] for row in f["log"] if row[5] <= t + extra)
            return (best - a["log"][-1][1]) * 100 / denom

        diag = f["rerank"]
        rows.append(
            dict(
                wall_diff_s=f["wall"] - a["wall"],
                lp_diff_s=f["lp_time"] - a["lp_time"],
                rerank_s=diag["rerank_time"],
                inclusive_ms=1000 * diag["rerank_time"] / diag["rerank_nodes"],
                fixed_nodes_pp=100 * (f["log"][1000][1] - a["log"][1000][1]) / denom,
                timed_pp=delta(0),
                free_rerank_optimistic_pp=delta(diag["rerank_time"]),
            )
        )
        print(
            seed,
            "wall diff, LP diff (s), timed delta (pp)",
            *[round(rows[-1][k], 4) for k in ("wall_diff_s", "lp_diff_s", "timed_pp")],
        )
    for k in rows[0]:
        vals = [r[k] for r in rows]
        print(
            k,
            round(mean(vals), 4),
            "positive",
            sum(v > 0 for v in vals),
            "/",
            len(vals),
        )


if __name__ == "__main__":
    main()
