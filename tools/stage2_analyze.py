"""
Stage 2A/2B analysis (results/latent_corr/stage2_preregistration.md).

python tools/stage2_analyze.py results/latent_corr/stage2_medium.jsonl
All means: first within instance, then over instances (n = 4 instances).
Regret = 1 - score(choice) / max score over the shortlist (or the full set).
"""
import argparse, json, math, random
from collections import defaultdict
from statistics import mean, median

EPS = 1e-6
SHORT = 3


def prod(g):
    return max(g[0], EPS) * max(g[1], EPS)


def ok(g):
    return g is not None and all(x is not None for x in g)


def argmax(keys, score, rank):
    """Highest score; ties go to the better (lower) rank."""
    return max(keys, key=lambda k: (score[k], -rank.get(k, 1e9)))


def child_gains(kid, cap, v0):
    """Gains at the child relative to the child's own value; sb is stored relative to v0."""
    gc = kid["obj"] - v0
    out = {}
    for k, g in kid["sb"].items():
        if ok(g):
            out[k] = [max(x - gc, 0.0) if x < cap - 1e-9 else cap - gc for x in g]
    return out, gc


def analyse(run, rng):
    O = defaultdict(list)
    for row in run["rows"]:
        v0, cap = row["v0"], row["cap"]
        top = [str(j) for j in row["top"]]
        short = top[:SHORT]
        rank = {j: i for i, j in enumerate(top)}
        par = {j: g for j, g in row["par_sb"].items() if ok(g)}
        if not all(j in par for j in short):
            O["skipped node (unresolved parent probe)"].append(1)
            continue
        P1 = {j: prod(par[j]) for j in par}
        best_s = max(P1[j] for j in short)
        best_all = max(P1.values())
        reg1 = lambda j: 1 - P1[j] / best_s
        sb3 = argmax(short, P1, rank)

        # ---- 2A: tableau estimates (pre-action) -------------------------
        O["one-step regret A3 (top-3)"].append(reg1(short[0]))
        O["one-step regret random (top-3)"].append(mean(reg1(j) for j in short))
        O["A3 top-3 regret vs all candidates"].append(1 - best_s / best_all)
        O["A3 top-1 regret vs all candidates"].append(1 - P1[short[0]] / best_all)
        if row.get("tab3") is not None:
            T = {j: g for j, g in zip(short, row["tab3"])}
            tch = argmax(short, {j: prod(T[j]) for j in short}, rank)
            O["one-step regret tableau (top-3)"].append(reg1(tch))
            O["tableau choice == SB3"].append(tch == sb3)
            for j in short:
                for e, x in zip(T[j], par[j]):
                    if x < cap - 1e-9:
                        O["tableau <= exact (valid lower estimate)"].append(e <= x + 1e-6)
                        if e > EPS and x > EPS:
                            O["log(exact / tableau)"].append(math.log(x / e))
                g, t = par[j], T[j]
                if abs(g[0] - g[1]) > 0.1 * max(g):
                    O["direction order correct: tableau"].append((t[0] > t[1]) == (g[0] > g[1]))
                    O["direction order correct: always up"].append(g[0] > g[1])
        O["tableau top-3 seconds"].append(row["tab3_s"])
        if row.get("tab_all") is not None:
            F = list(row["par_sb"])
            TA = {j: prod(g) for j, g in zip(F, row["tab_all"])}
            tt = sorted((j for j in F if j in par), key=lambda j: -TA[j])[:SHORT]
            O["proposal regret: tableau top-3 (+ exact)"].append(1 - max(P1[j] for j in tt) / best_all)
            O["proposal regret: A3 top-3 (+ exact)"].append(1 - best_s / best_all)
        O["tableau all seconds"].append(row["tab_all_s"])

        # ---- per hypothetical child -----------------------------------
        S2 = {X: {} for X in ("full", "refresh3", "refresh1", "inherit", "additive")}
        for a in short:
            g2 = {X: [] for X in S2}
            for side, key in enumerate(("u", "d")):
                kid = row["kids"][f"{a}:{key}"]
                if kid["status"] == "infeasible" or kid.get("closed") or kid["status"] != "ok":
                    if kid["status"] not in ("ok", "infeasible"):
                        O["unresolved child"].append(1)
                    for X in S2:
                        g2[X].append(cap)
                    continue
                cg, gc = child_gains(kid, cap, v0)
                if not cg:
                    for X in S2:
                        g2[X].append(cap)
                    continue
                Pc = {k: prod(g) for k, g in cg.items()}
                crank = {k: i for i, k in enumerate(map(str, kid["a3"]))}
                kfull = argmax(list(cg), Pc, crank)
                bestc = Pc[kfull]
                W = lambda k: min(cap, gc + min(cg[k]))          # two-level gain from v0
                ref3 = [k for k in map(str, kid["a3"][:3]) if k in cg]
                inh = [k for k in short if k != a and k in cg]
                picks = {"full": kfull,
                         "refresh3": argmax(ref3, Pc, crank) if ref3 else kfull,
                         "refresh1": ref3[0] if ref3 else kfull,
                         "inherit": argmax(inh, Pc, crank) if inh else (ref3[0] if ref3 else kfull)}
                O["inherited pool empty"].append(not inh)
                for X, k in picks.items():
                    g2[X].append(W(k))
                # additive two-step forecast from parent information only
                inh_par = [k for k in short if k != a and k in par]
                kadd = argmax(inh_par, P1, rank) if inh_par else None
                g2["additive"].append(min(cap, par[a][side]) if kadd is None
                                      else min(cap, par[a][side] + min(par[kadd])))
                # successor proposal quality at this child (follow-up decision)
                O["child: A3 refreshed top-1 regret"].append(1 - Pc[picks["refresh1"]] / bestc)
                O["child: A3 refreshed top-3 (+ exact) regret"].append(1 - Pc[picks["refresh3"]] / bestc)
                O["child: inherited (+ exact) regret"].append(
                    1 - Pc[argmax(inh, Pc, crank)] / bestc if inh else 1.0)
                stale = [k for k in cg if k in par]
                if stale:
                    ks = argmax(stale, P1, rank)
                    O["child: stale parent SB (additive) regret"].append(1 - Pc[ks] / bestc)
                O["child: winner in inherited pool"].append(kfull in inh)
                O["child: winner in A3 refreshed top-3"].append(kfull in ref3)
                O["child: A3 scoring seconds"].append(kid["a3_s"])
                # interactions g(b|a) - g(b), same direction; censored (capped) values excluded
                for b in cg:
                    if b == a or b not in par:
                        continue
                    for d in (0, 1):
                        x, y = par[b][d], cg[b][d]
                        if x >= cap - 1e-9 or gc + y >= cap - 1e-9 or x <= EPS:
                            continue
                        tag = "shortlist" if b in short else "all"
                        for t in {tag, "all"}:
                            O[f"interaction |I| ({t})"].append(abs(y - x))
                            O[f"second gain g(b|a) ({t})"].append(y)
                            O[f"interaction negative ({t})"].append(y < x - 1e-6)
                            O[f"factor > 2 change ({t})"].append(max(x, y) > 2 * max(min(x, y), EPS))
            for X in S2:
                S2[X][a] = max(g2[X][0], EPS) * max(g2[X][1], EPS)

        # ---- 2B: two-step planning on the shortlist ----------------------
        full = S2["full"]
        bestf = max(full.values())
        reg2 = lambda j: 1 - full[j] / bestf
        oracle = argmax(short, full, rank)
        choice = {"A3": short[0], "SB3 (one-step)": sb3,
                  **{f"two-step {X}": argmax(short, S2[X], rank) for X in S2 if X != "full"},
                  "two-step oracle (full child SB)": oracle}
        for name, j in choice.items():
            O[f"two-step regret: {name}"].append(reg2(j))
            O[f"one-step regret: {name}"].append(reg1(j))
            O[f"agrees with two-step oracle: {name}"].append(j == oracle)
        O["two-step regret: random"].append(mean(reg2(j) for j in short))
        O["SB3 differs from two-step oracle"].append(sb3 != oracle)
        O["node seconds"].append(row["secs"])
    return O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    a = ap.parse_args()
    runs = [json.loads(l) for l in open(a.jsonl)]
    print(f"instances {[r['seed'] for r in runs]}; nodes sampled {[len(r['rows']) for r in runs]}; "
          f"hashes unique {len({r['sha'] for r in runs}) == len(runs)}")
    print("thread violations:", [r["seed"] for r in runs if r["thread_violations"]] or "none",
          "| basis", sorted({r.get("basis_mode") for r in runs}),
          "| trajectory check:", [(r["seed"], r["check"], r["nodes"], r["bound"], r["main_iters"])
                                  for r in runs if r.get("check")])
    stats = [analyse(r, random.Random(r["seed"])) for r in runs]
    names = sorted(set().union(*stats))
    print("\nper-instance means, then mean [min, max]; n = observations")
    for k in names:
        vals = [mean(map(float, o[k])) for o in stats if o[k]]
        n = sum(len(o[k]) for o in stats)
        print(f"  {k:52s} n={n:5d} {mean(vals):9.4f} [{min(vals):.4f}, {max(vals):.4f}]")
    M = lambda k: mean(mean(map(float, o[k])) for o in stats if o[k])
    print("\n== pre-registered decisions ==")
    a3, tab = M("one-step regret A3 (top-3)"), M("one-step regret tableau (top-3)")
    print(f"  2A tableau: captures {(a3 - tab) / a3:.1%} of A-3's one-step top-3 regret "
          f"({a3:.4f} -> {tab:.4f}); median tableau top-3 time "
          f"{1000 * median(x for o in stats for x in o['tableau top-3 seconds']):.2f} ms")
    h = M("two-step regret: SB3 (one-step)")
    d = M("SB3 differs from two-step oracle")
    q1 = h >= 0.07 and d >= 0.20
    print(f"  2B Q1 headroom beyond one-step: SB3 two-step regret {h:.4f} (>= 0.07) and differs "
          f"{d:.1%} (>= 20%) -> {'PASS' if q1 else 'FAIL'}")
    for X in ("refresh3", "refresh1", "inherit", "additive"):
        r = M(f"two-step regret: two-step {X}")
        print(f"  2B Q2 two-step {X:9s}: regret {r:.4f}; recovers {(h - r) / h if h > 0 else float('nan'):.1%} "
              f"of SB3's two-step regret")
    rr, ra = M("two-step regret: two-step refresh3"), M("two-step regret: two-step additive")
    if h > 0:
        print(f"  2B successor/interaction mechanism (refresh3 beats additive by >= 25% of headroom): "
              f"{(ra - rr) / h:.1%} -> {'YES' if (ra - rr) / h >= 0.25 else 'NO'}")


if __name__ == "__main__":
    main()
