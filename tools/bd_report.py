"""
B + D report (docs/research/e3-bd-preregistration.md).

    PYTHONPATH=. python tools/bd_report.py
"""
import json
from pathlib import Path

import numpy as np

RULES = ("parent", "grandparent", "recent", "sibling", "nearest")


def main():
    R = [json.loads(l) for l in open("results/interventions/bd_basis.jsonl")]
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("B + D — choosing among existing valid bases at deep nodes (evaluation repetitions; hindsight chosen on selection repetitions)\n")
    summ = {}
    for tier in ("medium", "hard"):
        rows = [row for r in R if r["tier"] == tier for row in r["rows"]]
        if not rows:
            continue
        base = np.array([row["cands"]["parent"]["eval"] for row in rows])
        P(f"== {tier}: {len(rows)} deep nodes; parent-basis LP time median {np.median(base):.2f} ms, mean {base.mean():.2f} ms ==")
        P(f"  {'rule':12s} {'avail':>6s} {'median saved ms':>16s} {'mean saved ms':>14s} {'mean saved %':>13s} {'time wins':>10s} {'iters saved':>12s}")
        for rule in RULES + ("hindsight",):
            sav, pct, win, its, n = [], [], [], [], 0
            for row in rows:
                cd = row["cands"]
                if rule == "hindsight":
                    k = min(cd, key=lambda kk: cd[kk]["sel"])
                    extra = row["retrieval_ms"] if k == "nearest" else 0.0
                else:
                    if rule not in cd:
                        k = "parent"
                    else:
                        k = rule; n += 1
                    extra = row["retrieval_ms"] if rule == "nearest" else 0.0
                s = cd["parent"]["eval"] - (cd[k]["eval"] + extra)
                sav.append(s); pct.append(s / cd["parent"]["eval"]); win.append(s > 0)
                its.append(cd["parent"]["iters"] - cd[k]["iters"])
            avail = len(rows) if rule in ("parent", "hindsight") else n
            P(f"  {rule:12s} {avail:6d} {np.median(sav):16.3f} {np.mean(sav):14.3f} {100 * np.mean(sav) / base.mean():12.1f}% {np.mean(win):10.2f} {np.mean(its):12.1f}")
            summ[(tier, rule)] = 100 * np.mean(sav) / base.mean()
        P(f"  nearest-basis retrieval cost (charged above): median {np.median([row['retrieval_ms'] for row in rows]):.3f} ms")
        P("")
    best = {t: max((summ[(t, r)] for r in RULES[1:] if (t, r) in summ), default=0) for t in ("medium", "hard")}
    P("Decision: hindsight saving after charging retrieval — " + ", ".join(f"{t} {summ.get((t, 'hindsight'), 0):.1f}%" for t in ("medium", "hard")) +
      "; best simple rule — " + ", ".join(f"{t} {best[t]:.1f}%" for t in best) +
      " (close B+D if hindsight < 5%; a learned selector only if hindsight >> best rule)")
    Path("results/interventions/bd_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
