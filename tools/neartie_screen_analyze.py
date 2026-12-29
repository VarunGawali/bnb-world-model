"""Analysis of tools/neartie_screen.py (pre-registered in
results/latent_corr/neartie_preregistration.md)."""
import json, sys
import numpy as np

TAUS_MAIN = (0.95, 0.90, 0.85)
TAUS_PARETO = (1.0, 0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.50, 0.0)
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)


def cand(pr):
    """[[g, it, dt, st] up, down] -> (P, iters, secs) or None if any side unresolved."""
    if any(p[0] is None for p in pr):
        return None
    return pr[0][0] * pr[1][0], pr[0][1] + pr[1][1], pr[0][2] + pr[1][2]


def node_sets(row, hist, k):
    """Candidate table for A-3's top-k under history hist (gains always from h1)."""
    out = []
    for rank, j in enumerate(row["top"][:k]):
        c1 = cand(row["h1"][str(j)])
        if c1 is None:
            return None
        if hist == "h1":
            out.append((j, rank, c1[0], c1[1], c1[2]))
        else:
            ch = cand(row[hist][str(j)]) if hist in row else None
            if ch is None:
                return None
            out.append((j, rank, c1[0], ch[1], ch[2]))
    return out


def choose(tab, tau):
    pm = max(t[2] for t in tab)
    T = [t for t in tab if t[2] >= tau * pm - 1e-15]
    S = max(tab, key=lambda t: (t[2], -t[1]))
    K = min(T, key=lambda t: (t[3], -t[2], t[1]))
    return S, K, T


def main(path):
    R = [json.loads(l) for l in open(path)]
    print(f"instances {[r['seed'] for r in R]}; thread violations "
          f"{[r['seed'] for r in R if r['thread_violations']] or 'none'}; load1 {min(r['load1'] for r in R):.2f}–{max(r['load1'] for r in R):.2f}")
    for r in R:
        if "check" in r:
            ok = r["check"]["nodes"] == r["nodes"] and abs(r["check"]["bound"] - r["bound"]) < 1e-9 and r["check"]["main_iters"] == r["main_iters"]
            print(f"trajectory check (seed {r['seed']}): probes {'do NOT change' if ok else 'CHANGE'} the A-3 trajectory "
                  f"(nodes {r['nodes']}/{r['check']['nodes']}, bound {r['bound']:.6f}/{r['check']['bound']:.6f}, iters {r['main_iters']}/{r['check']['main_iters']})")
    print(f"eligible deep nodes: {sum(r['n_elig'] for r in R)} ({np.mean([r['n_elig'] for r in R]):.0f}/instance); "
          f"main LP iterations {np.mean([r['main_iters'] for r in R]):.0f}/instance, main LP time {np.mean([r['main_lp_time'] for r in R]):.1f} s")

    # --- probe-label validity: predicted (h1) vs realised child iterations for A-3's choice
    pred, real = [], []
    for r in R:
        for row in r["rows"]:
            pr = row["h1"][str(row["choice"])]
            for kid, side in zip(row["kids"], pr):
                p = r["proc"].get(str(kid))
                if p is not None and side[0] is not None:
                    pred.append(side[1]); real.append(p[1])
    pred, real = np.array(pred, float), np.array(real, float)
    if len(pred):
        from scipy.stats import spearmanr
        print(f"probe vs real child LP iterations (A-3 choice, processed children n = {len(pred)}): "
              f"Spearman {spearmanr(pred, real).correlation:.3f}, median real/pred {np.median((real + 1) / (pred + 1)):.2f}, "
              f"exact match {np.mean(pred == real):.1%}")

    # --- children processed within budget (observable for A-3's choice only)
    for B in (1000, 2000):
        both = [all(r["proc"].get(str(k), [10 ** 9])[0] <= B for k in row["kids"]) for r in R for row in r["rows"] if row["n_at"] < B]
        one = [any(r["proc"].get(str(k), [10 ** 9])[0] <= B for k in row["kids"]) for r in R for row in r["rows"] if row["n_at"] < B]
        print(f"A-3's chosen children processed by node {B}: both {np.mean(both):.1%}, at least one {np.mean(one):.1%} (nodes branched before {B}: {len(both)})")

    for k in (5, 2):
        print(f"\n######## top-{k} ########")
        for tau in TAUS_MAIN:
            tag = "PRIMARY" if tau == 0.95 else "exploratory"
            per = []
            agg = dict(n=0, unres=0, tie=0, chS=0, chA=0, WS=0, WK=0, WA=0, WJ=0, TS=0, TK=0, TA=0, TJ=0, wS=0.0, wK=0.0)
            for r in R:
                a = dict(n=0, WS=0, WK=0, WJ=0, chS=0)
                for row in r["rows"]:
                    tab = node_sets(row, "h1", k)
                    agg["n"] += 1
                    if tab is None:
                        agg["unres"] += 1; continue
                    S, K, T = choose(tab, tau)
                    A3 = tab[0]
                    agg["tie"] += len(T) >= 2; agg["chS"] += K[0] != S[0]; agg["chA"] += K[0] != A3[0]
                    agg["WS"] += S[3]; agg["WK"] += K[3]; agg["WA"] += A3[3]; agg["WJ"] += np.mean([t[3] for t in T])
                    agg["TS"] += S[4]; agg["TK"] += K[4]; agg["TA"] += A3[4]; agg["TJ"] += np.mean([t[4] for t in T])
                    # realised weight: share of A-3's real children processed by 2,000 nodes (observable proxy)
                    w = np.mean([r["proc"].get(str(kk), [10 ** 9])[0] <= 2000 for kk in row["kids"]])
                    agg["wS"] += w * S[3]; agg["wK"] += w * K[3]
                    a["n"] += 1; a["WS"] += S[3]; a["WK"] += K[3]; a["WJ"] += np.mean([t[3] for t in T]); a["chS"] += K[0] != S[0]
                per.append(a)
            n = agg["n"] - agg["unres"]
            print(f"\n== τ = {tau} ({tag}) — all eligible nodes incl. zero-saving (n = {n}, unresolved {agg['unres']}) ==")
            print(f"  near-tie set |T| ≥ 2: {agg['tie'] / n:.1%}; K ≠ S: {agg['chS'] / n:.1%}; K ≠ A-3: {agg['chA'] / n:.1%}")
            print(f"  child-LP iterations  S {agg['WS']:.0f} | A-3 {agg['WA']:.0f} | J (random in T) {agg['WJ']:.0f} | K {agg['WK']:.0f}")
            print(f"  saving K vs S {100 * (agg['WS'] - agg['WK']) / agg['WS']:.2f}% | vs J {100 * (agg['WJ'] - agg['WK']) / agg['WJ']:.2f}% | "
                  f"vs A-3 {100 * (agg['WA'] - agg['WK']) / agg['WA']:.2f}% | (S − K) as % of all main-trajectory LP iterations "
                  f"{100 * (agg['WS'] - agg['WK']) / sum(r['main_iters'] for r in R):.2f}%")
            print(f"  child-LP seconds    saving K vs S {100 * (agg['TS'] - agg['TK']) / agg['TS']:.2f}% | vs J {100 * (agg['TJ'] - agg['TK']) / agg['TJ']:.2f}% | "
                  f"(S − K) as % of main LP time {100 * (agg['TS'] - agg['TK']) / sum(r['main_lp_time'] for r in R):.2f}%")
            print(f"  weighted by children processed by 2,000 nodes: saving K vs S {100 * (agg['wS'] - agg['wK']) / max(agg['wS'], 1e-9):.2f}%")
            sv = [100 * (a["WS"] - a["WK"]) / a["WS"] for a in per if a["WS"] > 0]
            sj = [100 * (a["WJ"] - a["WK"]) / a["WJ"] for a in per if a["WJ"] > 0]
            print(f"  per instance: saving vs S mean {np.mean(sv):.2f}% (range {min(sv):.2f}–{max(sv):.2f}; ≥ 5% on {sum(x >= 5 for x in sv)}/{len(sv)}); "
                  f"vs J mean {np.mean(sj):.2f}%; K ≠ S {np.mean([a['chS'] / max(a['n'], 1) for a in per]):.1%}")

        # --- stability across solver histories (sampled nodes, primary τ)
        print(f"\n== stability of the cost-aware choice across histories (top-{k}, τ = 0.95, sampled nodes with |T| ≥ 2) ==")
        for hist, lab in (("h1r", "identical repeat"), ("h2", "parent re-solved cold → other basis"), ("h3", "children cold")):
            same, n, pair_agree, pair_n = 0, 0, 0, 0
            for r in R:
                for row in r["rows"]:
                    if hist not in row:
                        continue
                    t1, th = node_sets(row, "h1", k), node_sets(row, hist, k)
                    if t1 is None or th is None:
                        continue
                    _, K1, T1 = choose(t1, 0.95)
                    if len(T1) < 2:
                        continue
                    Th = [t for t in th if t[0] in {x[0] for x in T1}]
                    Kh = min(Th, key=lambda t: (t[3], -t[2], t[1]))
                    n += 1; same += Kh[0] == K1[0]
                    w1 = {t[0]: t[3] for t in T1}; wh = {t[0]: t[3] for t in Th}
                    ids = list(w1)
                    for i in range(len(ids)):
                        for j in range(i + 1, len(ids)):
                            d1, dh = w1[ids[i]] - w1[ids[j]], wh[ids[i]] - wh[ids[j]]
                            if d1 != 0:
                                pair_n += 1; pair_agree += np.sign(d1) == np.sign(dh)
            if n:
                print(f"  {hist:4s} ({lab}): same cheapest choice {same}/{n} = {same / n:.1%}; pairwise work-order agreement "
                      f"{pair_agree}/{pair_n} = {pair_agree / max(pair_n, 1):.1%}")

    # --- A-3 SB regret on full-SB nodes
    print("\n== SB regret (product SB over ALL candidates, sampled nodes; regret = 1 − P(choice)/max P) ==")
    reg = {x: [] for x in ("A-3", "S2", "S5", "K5", "K2")}
    inT = {"top2": 0, "top5": 0}; n = 0
    for r in R:
        for row in r["rows"]:
            if "sb_all" not in row:
                continue
            P = {int(j): cand(v)[0] for j, v in row["sb_all"].items() if cand(v) is not None}
            if not P or row["choice"] not in P:
                continue
            pm = max(P.values()); best = max(P, key=P.get); n += 1
            reg["A-3"].append(1 - P[row["choice"]] / pm)
            inT["top2"] += best in row["top"][:2]; inT["top5"] += best in row["top"][:5]
            for k in (2, 5):
                tab = node_sets(row, "h1", k)
                if tab is None:
                    continue
                S, K, _ = choose(tab, 0.95)
                reg[f"S{k}"].append(1 - S[2] / pm); reg[f"K{k}"].append(1 - K[2] / pm)
    print(f"  nodes {n}; SB-best within A-3 top-2 {inT['top2'] / max(n, 1):.1%}, top-5 {inT['top5'] / max(n, 1):.1%}")
    for x, v in reg.items():
        if v:
            print(f"  {x:4s} mean regret {np.mean(v):.3f} (median {np.median(v):.3f})")

    # --- Pareto: branching quality vs child-LP work (top-5, h1)
    print("\n== quality–work trade-off over A-3's top-5 (all eligible nodes; quality = P / max top-5 P; work relative to S) ==")
    tabs = [node_sets(row, "h1", 5) for r in R for row in r["rows"]]
    tabs = [t for t in tabs if t is not None]
    WS = sum(max(t, key=lambda x: (x[2], -x[1]))[3] for t in tabs)
    q = lambda c, t: c[2] / max(x[2] for x in t)
    print("  rule                     mean quality   work vs S   K ≠ S")
    A3q = np.mean([q(t[0], t) for t in tabs]); A3w = sum(t[0][3] for t in tabs) / WS
    print(f"  A-3 (top-1)              {A3q:12.3f}   {A3w:9.3f}")
    for tau in TAUS_PARETO:
        ch = [choose(t, tau) for t in tabs]
        print(f"  cheapest with P ≥ {tau:4.2f}·max {np.mean([q(K, t) for (S, K, T), t in zip(ch, tabs)]):12.3f}   "
              f"{sum(K[3] for S, K, T in ch) / WS:9.3f}   {np.mean([K[0] != S[0] for S, K, T in ch]):.1%}")
    for lam in LAMBDAS:
        pick = [max(t, key=lambda c: np.log(q(c, t) + 1e-12) - lam * np.log(c[3] + 1)) for t in tabs]
        print(f"  argmax log q − {lam:4.2f}·log(1+work) {np.mean([q(c, t) for c, t in zip(pick, tabs)]):6.3f}   "
              f"{sum(c[3] for c in pick) / WS:9.3f}")
    # oracle frontier: correlation of quality and work within nodes
    from scipy.stats import spearmanr
    rho = [spearmanr([c[2] for c in t], [c[3] for c in t]).correlation for t in tabs if len(t) >= 3 and len({c[3] for c in t}) > 1]
    print(f"  within-node Spearman(P, work) over top-5: median {np.nanmedian(rho):+.3f} (n = {len(rho)})")


if __name__ == "__main__":
    main(sys.argv[1])
