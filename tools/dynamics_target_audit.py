"""Exploratory diagnostics on corrected A-3 probes. No fitting or solver calls.

Usage from the repository root: python tools/dynamics_target_audit.py
All averages first average within instance, then over nonempty instances.
"""
import json
from collections import defaultdict
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "results/latent_corr/neartie_medium.jsonl"


def gains(obs, row):
    """Columns follow neartie_screen._probe and _push_children, up then down."""
    assert len(obs) == 2 and all(x[3] == "ok" for x in obs)
    u, d = (x[0] for x in obs)
    assert min(u, d) > 1e-6
    assert row["ub"] is None or max(u, d) < row["ub"] - row["v0"]
    return u, d


def product(pair):
    return pair[0] * pair[1]


def rate(pair):
    """Abstract repeated-split tree growth rate. Smaller is better."""
    u, d = pair
    l, h = 0, log(2) / min(u, d)
    for _ in range(40):
        m = (l + h) / 2
        if exp(-u*m) + exp(-d*m) > 1:
            l = m
        else:
            h = m
    return h


def audit(run):
    rows = run["rows"]
    assert run["nodes"] == 2000 and len(rows) == 1985
    by_id = {r["node"]: r for r in rows}
    parents = {kid: (r, side) for r in rows for side, kid in enumerate(r["kids"])}
    assert len(parents) == 2 * len(rows)
    out = defaultdict(list)
    for r in rows:
        assert r["top"][0] == r["choice"]
        ids = [str(j) for j in r["top"][:3]]
        g = [gains(r["h1"][j], r) for j in ids]
        p = [product(x) for x in g]
        best = max(range(3), key=p.__getitem__)
        gap = 1 - p[0]/p[best]
        out["A3 loss relative to best of three"].append(gap)
        out["different winner"].append(best != 0)
        for level in (0.05, 0.10, 0.20, 0.30):
            out[f"loss above {level}"].append(gap > level)
            out[f"mass above {level}"].append(gap if gap > level else 0)
        # Direction-free product supervision cannot distinguish balanced siblings.
        for u, d in g:
            out["up larger"].append(u > d)
            out["side ratio above 2"].append(max(u, d) > 2*min(u, d))
            out["balanced overstatement of min"].append(sqrt(u*d) / min(u, d) - 1)
            out["abs half log ratio"].append(abs(log(u/d))/2)
        # Different planning functions queried on the exact same pairs.
        rates = [rate(x) for x in g]
        k = min(range(3), key=rates.__getitem__)
        out["growth winner differs from product"].append(k != best)
        out["relative growth excess product"].append(rates[best]/rates[k] - 1)
        out["relative growth excess A3"].append(rates[0]/rates[k] - 1)
        out["product regret of growth winner"].append(1 - p[k]/p[best])
        # A logged child represents only the actual A-3 first decision.
        if r["node"] not in parents:
            continue
        a, side = parents[r["node"]]
        assert a["depth"] + 1 == r["depth"] and a["n_at"] < r["n_at"]
        u, d = gains(a["h1"][str(a["choice"])], a)
        discrepancy = abs(r["v0"] - a["v0"] - (u, d)[side])
        assert discrepancy < 1e-5, discrepancy
        out["linked LP error"].append(discrepancy)
        pool = list(map(str, a["top"][1:3]))
        out["child first pick in parent residual two"].append(ids[0] in pool)
        out["child first pick in parent residual four"].append(r["choice"] in a["top"][1:5])
        if "sb_all" not in r:
            continue
        # Only complete probes allow testing membership in the child candidate set.
        all_g = r["sb_all"]
        out["full labels up fraction"].append(side == 0)
        assert len(all_g) == r["nF"]
        avail = [j for j in pool if j in all_g]
        out["remaining two both fractional"].append(len(avail) == 2)
        out["remaining two neither fractional"].append(len(avail) == 0)
        out["remaining two fraction surviving"].append(len(avail)/2)
        ceiling = max(product([x[0] for x in obs]) for obs in all_g.values())
        assert ceiling > 0
        out["child top three full regret"].append(1 - max(p)/ceiling)
        # Decompose the full regret into proposal loss and stale ranking loss.
        # These are two offline oracles. A3 does not observe parent SB products.
        for k in (2, 4):
            prior = [str(j) for j in a["top"][1:k+1] if str(j) in all_g]
            if not prior:
                out[f"no proposal {k}"].append(1)
                continue
            scores = {j: product(gains(all_g[j], r)) for j in prior}
            old = max(prior, key=lambda j: product(gains(a["h1"][j], a)))
            best = max(scores.values())
            assert best <= ceiling
            out[f"oracle inherited {k} regret"].append(1 - best/ceiling)
            out[f"oracle inherited {k} winner"].append(best == ceiling)
            out[f"stale SB {k} regret"].append(1 - scores[old]/ceiling)
            out[f"proposal share {k}"].append(1 - best/ceiling)
            out[f"inherited {k} A3 first regret"].append(1 - scores[prior[0]]/ceiling)
            out[f"new child {k} proposals regret"].append(
                1 - max(product(gains(all_g[str(j)], r)) for j in r["top"][:k])/ceiling)
            # Test a single oracle introduction of the child's top A3 choice.
            extra = product(gains(all_g[ids[0]], r))
            out[f"add fresh one to {k} regret"].append(1 - max(extra, best)/ceiling)
        # Matched proposal slots, oracle evaluation. Wrong-direction candidates
        # get zero if not fractional. No child observations are deployable inputs.
        sibling = by_id.get(a["kids"][1 - side])
        if sibling is not None:
            assert sibling["depth"] == r["depth"]
            sib_ids = list(map(str, sibling["top"][:2]))
            def score(j):
                return product(gains(all_g[j], r)) if j in all_g else 0.0
            true = max(map(score, ids[:2]))
            other = max(map(score, sib_ids))
            out["paired true proposal regret"].append(1 - true/ceiling)
            out["paired sibling proposal regret"].append(1 - other/ceiling)
            out["sibling regret minus true"].append((true - other)/ceiling)
            out["sibling proposal fraction invalid"].append(
                sum(j not in all_g for j in sib_ids)/2)
            out[f"paired delta side {side}"].append((true - other)/ceiling)
            if all(j in all_g for j in sib_ids):
                out["paired delta both sibling picks eligible"].append((true - other)/ceiling)
            out["same first choice as sibling"].append(ids[0] == sib_ids[0])
            # One retained slot, one new slot. Both share a fixed old candidate.
            fixed = pool[0]
            for source, idx in [("true", ids), ("sibling", sib_ids)]:
                fresh = next(j for j in idx if j != fixed)
                out[f"retain one plus {source} regret"].append(
                    1 - max(score(fixed), score(fresh))/ceiling)
            out["paired inherited regret"].append(1 - max(map(score, pool))/ceiling)
        pool_products = []
        old_products = []
        for j in avail:
            old = gains(a["h1"][j], a)
            new = gains(all_g[j], r)
            old_products.append(product(old))
            pool_products.append(product(new))
            for b, c in zip(old, new):
                # Second intervention response minus the additive parent forecast.
                g_first = (u, d)[side]
                joint = g_first + c
                assert joint >= max(b, g_first) - 1e-6
                out["joint interaction negative"].append(c < b - 1e-6)
                out["joint interaction positive"].append(c > b + 1e-6)
                out["abs interaction raw"].append(abs(c-b))
                out["max floor abs error raw"].append(joint - max(b, g_first))
                out["actual second gain raw"].append(c)
                out["surviving side log error"].append(abs(log(b/c)))
                out["surviving side above factor 2"].append(max(b, c) > 2*min(b, c))
        out["contains full child winner"].append(ceiling in pool_products)
        if avail:
            out["remaining pool regret when available"].append(1 - max(pool_products)/ceiling)
        if len(avail) == 2:
            j = int(old_products[1] > old_products[0])
            out["pair winner changed"].append(pool_products[j] < max(pool_products))
            out["pair repeat regret"].append(1 - pool_products[j]/max(pool_products))
    for level in (0.05, 0.10, 0.20, 0.30):
        num = out.pop(f"mass above {level}")
        out[f"loss share above {level}"].append(sum(num)/sum(out["A3 loss relative to best of three"]))
    for k in (2, 4):
        out[f"proposal share {k}"] = [
            sum(out[f"proposal share {k}"])/sum(out[f"stale SB {k} regret"])]
    return out


if __name__ == "__main__":
    with DATA.open() as stream:
        runs = [json.loads(line) for line in stream]
    assert len({r["sha"] for r in runs}) == len(runs) == 10
    assert {r["seed"] for r in runs} == set(range(750100, 750110))
    assert not any(r["thread_violations"] for r in runs)
    stats = [audit(run) for run in runs]
    print("Per-instance means, then mean [min,max]. n = number of observations, not independent trials.")
    for name in sorted(set().union(*stats)):
        vals = [mean(o[name]) for o in stats if o[name]]
        n = sum(len(o[name]) for o in stats)
        print(f"{name:43} n={n:6} i={len(vals):2} {mean(vals):.6f} [{min(vals):.6f},{max(vals):.6f}]")
