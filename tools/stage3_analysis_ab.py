"""
Stage 3 exploratory analyses A (selective intervention) and B (cached-price
global feature) — docs/research/stage3a-plan.md §15 (criteria recorded before
execution). Saved data and frozen checkpoints only; reporting instances
1645-1649 are not used.

    PYTHONPATH=. python tools/stage3_analysis_ab.py > results/stage3/analysis_ab.txt
"""
import json
from pathlib import Path

import numpy as np
import torch

import tools.stage3_train as T

FLOOR, EPS, NZ = 1e-6, 1e-3, 1e-4
COVS = (0.05, 0.10, 0.20, 0.30, 0.50)
HIST = (("current", 0), ("prev8", 8), ("prev32", 32), ("prev64", 64), ("all", None))
SEL = list(T.SELECT)
TRN = list(T.TRAIN)


def logp(g):
    return np.log(np.maximum(g[..., 0], FLOOR)) + np.log(np.maximum(g[..., 1], FLOOR))


def frozen_preds(D, arm, suf):
    """Predicted gains (N, 3, 2) for each of 3 seeds, all rows."""
    out = []
    for sd in range(3):
        m = T.make(arm); m.load_state_dict(torch.load(T.MODELS / f"{arm}_s{sd}{suf}.pt")); m.eval()
        out.append(T.predict(m, D, torch.arange(len(D["seed"])))["gain"].numpy().astype(np.float64))
    return out


# ------------------------------------------------------------------ A
def analysis_A(D, g, v, preds, name, P):
    seed = D["seed"]
    rows = np.flatnonzero(np.isin(seed, SEL))
    L = np.where(v, logp(g), -np.inf)[rows]
    inst = seed[rows]
    res = {c: [] for c in COVS + ("unrestricted",)}
    rnd = {c: [] for c in COVS}
    dec_pred, dec_real = [], []
    oracle, a3reg = [], []
    for gp in preds:
        Lh = np.where(v[rows], logp(gp[rows]), -np.inf)
        ch = Lh[:, 1:]
        jh = 1 + np.argmax(ch == ch.max(1, keepdims=True), 1)        # challenger, ties to rank
        n = np.arange(len(rows))
        dh = Lh[n, jh] - Lh[:, 0]
        dr = L[n, jh] - L[:, 0]
        full = dh > 0
        per = lambda sw: {s: dict(net=float(np.where(sw, dr, 0)[inst == s].mean()),
                                  gain=float(np.where(sw, np.maximum(dr, 0), 0)[inst == s].mean()),
                                  damage=float(np.where(sw, np.maximum(-dr, 0), 0)[inst == s].mean()),
                                  cov=float(sw[inst == s].mean())) for s in SEL}
        res["unrestricted"].append(per(full))
        for c in COVS:
            tau = np.quantile(dh, 1 - c)
            sw = dh >= tau
            res[c].append(per(sw))
            # random thinning of the unrestricted switches to the same count, per instance expectation
            ratio = min(1.0, sw.sum() / max(full.sum(), 1))
            rnd[c].append({s: {k: ratio * res["unrestricted"][-1][s][k] for k in ("net", "gain", "damage")} for s in SEL})
        q = np.quantile(dh, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, dh, side="right") - 1, 0, 9)
        dec_pred.append([dh[b == k].mean() for k in range(10)]); dec_real.append([dr[b == k].mean() for k in range(10)])
        oracle.append({s: float(np.maximum(dr, 0)[inst == s].mean()) for s in SEL})
        a3reg.append({s: float((L.max(1) - L[:, 0])[inst == s].mean()) for s in SEL})

    def m(lst, s, k):
        return float(np.mean([x[s][k] for x in lst]))

    def pooled(lst, k):
        return float(np.mean([m(lst, s, k) for s in SEL]))

    P(f"\n=== A. Selective intervention — {name} (selection instances 1640-1644; mean of 3 seeds) ===")
    P(f"A-3 regret {np.mean([np.mean(list(x.values())) for x in a3reg]):.4f}; oracle E[max(0, Δ_{name})] "
      f"{np.mean([np.mean(list(x.values())) for x in oracle]):.4f}")
    un = pooled(res["unrestricted"], "net")
    P(f"{'coverage':>12s} {'cov':>6s} {'net':>8s} {'gain':>8s} {'damage':>8s} | {'rnd net':>8s} {'rnd gain':>8s} {'rnd dmg':>8s} | "
      f"{'net>rnd':>7s}  per-instance net (vs rnd)")
    out = {}
    for c in COVS + ("unrestricted",):
        r = res[c]
        line = f"{str(c):>12s} {pooled(r, 'cov'):6.3f} {pooled(r, 'net'):8.4f} {pooled(r, 'gain'):8.4f} {pooled(r, 'damage'):8.4f} | "
        if c in rnd:
            wins = sum(m(r, s, "net") > m(rnd[c], s, "net") for s in SEL)
            line += f"{pooled(rnd[c], 'net'):8.4f} {pooled(rnd[c], 'gain'):8.4f} {pooled(rnd[c], 'damage'):8.4f} | {wins:>5d}/5  "
            line += " ".join(f"{m(r, s, 'net'):+.4f}({m(rnd[c], s, 'net'):+.4f})" for s in SEL)
            out[c] = dict(net=pooled(r, "net"), rnd=pooled(rnd[c], "net"), wins=wins, gain=pooled(r, "gain"), damage=pooled(r, "damage"))
        else:
            line += f"{'':>8s} {'':>8s} {'':>8s} | {'':>7s}  " + " ".join(f"{m(r, s, 'net'):+.4f}" for s in SEL)
        P(line)
    best = max(COVS, key=lambda c: out[c]["net"])
    passed = any(out[c]["net"] >= 1.5 * un and out[c]["wins"] >= 4 for c in COVS)
    P(f"best coverage on selection: {best} (net {out[best]['net']:.4f} vs unrestricted {un:.4f}); "
      f"A criterion (some c: net >= 1.5x unrestricted and > random on >= 4/5): {'POSITIVE' if passed else 'NEGATIVE'}")
    P("calibration by predicted-advantage decile (pooled; low -> high): predicted / realised")
    P("  " + "  ".join(f"{p:+.3f}/{r:+.3f}" for p, r in zip(np.mean(dec_pred, 0), np.mean(dec_real, 0))))
    return dict(table=out, unrestricted=un, best=best, positive=passed,
                deciles=dict(pred=np.mean(dec_pred, 0).tolist(), real=np.mean(dec_real, 0).tolist()))


# ------------------------------------------------------------------ B
def price_features(seed_inst):
    """Per recorded node, candidate, direction: cached-price lower bounds for every history setting."""
    from tools.run_benchmark import instance
    A, b, c = instance("medium", seed_inst, 0)
    A = np.asarray(A, np.float64); b = np.asarray(b, np.float64); c = np.asarray(c, np.float64)
    d = np.load(f"checkpoints/stage3/medium_{seed_inst}.npz")
    Y = d["par_y"].astype(np.float64)                                # (N, m) prices, processing order
    n = A.shape[1]
    bits = np.unpackbits(d["par_bits"], axis=1)[:, :2 * n].reshape(-1, 2, n).astype(bool)
    fix1, fix0 = bits[:, 0], bits[:, 1]
    free = ~(fix1 | fix0)
    R = c[None, :] - Y @ A                                            # (N, n) reduced costs of every stored price
    by = Y @ b
    Dts = by[None, :] + free.astype(np.float64) @ np.minimum(R, 0).T + fix1.astype(np.float64) @ R.T   # D_t(y_s), (Nt, Ns)
    delta = d["v"][:, None] - Dts
    top = d["top"]
    N = len(top)
    out = {}
    for name, k in HIST:
        gp = np.zeros((N, 3, 2))
        for t in range(N):
            lo = 0 if k is None else max(0, t - k)
            S = np.r_[np.arange(lo, t), t]                            # earlier recorded nodes + current
            for q in range(3):
                j = top[t, q]
                if j < 0:
                    continue
                rj = R[S, j]
                gp[t, q, 0] = max(0.0, (np.maximum(rj, 0) - delta[t, S]).max())
                gp[t, q, 1] = max(0.0, (np.maximum(-rj, 0) - delta[t, S]).max())
        out[name] = gp
    cur_delta = np.abs(np.diag(delta))
    return out, cur_delta, d["kid_graw"].astype(np.float64)


def ccorr(x, y, mask):
    """Within-node centred correlation over valid candidates (nodes with all 3 valid)."""
    x = x[mask]; y = y[mask]
    xc = x - x.mean(1, keepdims=True); yc = y - y.mean(1, keepdims=True)
    if xc.std() < 1e-12 or yc.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(xc.ravel(), yc.ravel())[0, 1])


def analysis_B(D, g, v, predsG, P):
    seed = D["seed"]
    gG = np.mean(predsG, 0)                                           # G prediction averaged over 3 seeds
    stats = {name: {} for name, _ in HIST}
    sanity = {}
    for s in TRN + SEL:
        rows = np.flatnonzero(seed == s)
        feats, cd, graw = price_features(s)
        sanity[s] = float(cd.max())
        vv = v[rows]; full = vv.all(1)
        gt = g[rows]; gr = gt - gG[rows]                               # true raw gains, G raw residuals
        mt = logp(gt) / 2
        mG = logp(gG[rows]) / 2
        for name, _ in HIST:
            f = feats[name]
            nz = (f > NZ) & vv[..., None]
            any_nz = nz.any(-1)
            st = dict(nz_any=float(any_nz[vv].mean()), nz_up=float(nz[..., 0][vv].mean()), nz_dn=float(nz[..., 1][vv].mean()),
                      viol=int(((f > graw + 1e-4) & vv[..., None]).sum()), max_excess=float(np.max(np.where(vv[..., None], f - graw, -np.inf))))
            # how often candidates at a node are distinguished
            fp = f[full]
            st["distinguish"] = float((np.abs(fp - fp[:, :1]).max((1, 2)) > NZ).mean())
            # raw directional correlation with the true gain
            st["raw_corr"] = float(np.corrcoef(f[vv].ravel(), gt[vv].ravel())[0, 1]) if f[vv].std() > 1e-12 else np.nan
            # primary: within-node centred, raw, per direction pooled
            xs = np.concatenate([f[..., 0][full], f[..., 1][full]]); ys = np.concatenate([gr[..., 0][full], gr[..., 1][full]])
            st["prim_resid_ccorr"] = ccorr(xs, ys, np.ones(len(xs), bool))
            st["true_ccorr_raw"] = ccorr(np.concatenate([f[..., 0][full], f[..., 1][full]]),
                                         np.concatenate([gt[..., 0][full], gt[..., 1][full]]), np.ones(2 * full.sum(), bool))
            # floored log-product scale
            mp = 0.5 * (np.log(f[..., 0] + EPS) + np.log(f[..., 1] + EPS))
            st["m_ccorr_true"] = ccorr(mp, mt, full)
            st["m_ccorr_resid"] = ccorr(mp, mt - mG, full)
            nzn = full & any_nz.any(1)
            st["m_ccorr_resid_nz"] = ccorr(mp, mt - mG, nzn)
            st["n_nz_nodes"] = int(nzn.sum())
            # pairwise
            pa, pb = [0, 0, 1], [1, 2, 2]
            dp = mp[:, pa] - mp[:, pb]; dt = mt[:, pa] - mt[:, pb]; dres = (mt - mG)[:, pa] - (mt - mG)[:, pb]
            ok = vv[:, pa] & vv[:, pb] & (np.abs(dp) > 1e-9) & (np.abs(dt) > 1e-9)
            st["pair_acc"] = float(((dp > 0) == (dt > 0))[ok].mean()) if ok.any() else np.nan
            st["pair_frac"] = float(ok.sum() / max((vv[:, pa] & vv[:, pb]).sum(), 1))
            st["pair_corr_resid"] = float(np.corrcoef(dp[ok], dres[ok])[0, 1]) if ok.sum() > 2 and dp[ok].std() > 0 else np.nan
            stats[name][s] = st
        print(f"[B {s}]", flush=True)

    P("\n=== B. Cached-price global feature (prices from earlier recorded nodes of the same instance only) ===")
    P(f"sanity: max |δ_t(current dual)| over all nodes = {max(sanity.values()):.2e} (should be ~0; float32 duals)")
    keys = ["nz_any", "nz_up", "nz_dn", "distinguish", "raw_corr", "true_ccorr_raw", "prim_resid_ccorr",
            "m_ccorr_true", "m_ccorr_resid", "m_ccorr_resid_nz", "pair_frac", "pair_acc", "pair_corr_resid"]
    out = {}
    for grp_name, grp in (("selection 1640-1644", SEL), ("training 1600-1639 (G in-sample)", TRN)):
        P(f"\n-- {grp_name}: per-instance means --")
        P(f"{'history':>8s} " + " ".join(f"{k:>16s}" for k in keys) + f" {'viol':>5s}")
        for name, _ in HIST:
            vals = {k: np.nanmean([stats[name][s][k] for s in grp]) for k in keys}
            viol = sum(stats[name][s]["viol"] for s in grp)
            P(f"{name:>8s} " + " ".join(f"{vals[k]:16.3f}" for k in keys) + f" {viol:5d}")
            out.setdefault(grp_name, {})[name] = {**{k: float(vals[k]) for k in keys}, "viol": int(viol)}
    P("\nprimary (raw, centred, vs G residual) per selection instance:")
    for name, _ in HIST:
        P(f"  {name:>8s} " + " ".join(f"{s}:{stats[name][s]['prim_resid_ccorr']:+.3f}" for s in SEL) +
          f"   nonzero {np.mean([stats[name][s]['nz_any'] for s in SEL]):.3f}")
    s64 = [stats["prev64"][s] for s in SEL]
    passB = np.mean([x["nz_any"] for x in s64]) >= 0.20 and sum((x["prim_resid_ccorr"] or 0) >= 0.10 for x in s64) >= 4
    P(f"B criterion (H = prev64: nonzero >= 20% and primary >= 0.10 on >= 4/5 selection instances): {'POSITIVE' if passB else 'NEGATIVE'}")
    m, n = 500, 1000
    P("\nCost by operation count (medium, m = 500 rows, n = 1,000 cols, nnz ≈ 5% of m·n = 25k), per node, history H:")
    P("  per new price vector (once, cached): r = c − Aᵀy (≈ 25k mult-adds, sparse), store r (n floats = 4 kB float32) + bᵀy")
    P("  per node: D_t(y_s) for H vectors = H·n mult-adds over the free/fixed masks (64k for H = 64);")
    P("            incremental update possible (only fixed columns change along a path)")
    P("  per candidate: 2 × H max-ops on r_j(y_s) − δ_t (negligible)")
    P(f"  memory: H·n float32 = {64 * n * 4 / 1024:.0f} kB for H = 64; all {1985} recorded nodes ≈ {1985 * n * 4 / 2**20:.1f} MB")
    return dict(stats={k: {str(s): v for s, v in d.items()} for k, d in stats.items()}, table=out, positive=bool(passB),
                sanity_max_delta=max(sanity.values()))


def main():
    torch.set_num_threads(4)
    D = T.load()
    raw = dict(np.load(T.DATA))
    g = raw["g"].astype(np.float64)
    v = D["valid"].numpy()
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    P("Stage 3 analyses A and B — EXPLORATORY (criteria recorded in stage3a-plan.md §15 before execution)")
    pG = frozen_preds(D, "G", "_hp0.3")
    pC = frozen_preds(D, "C", "")
    A_G = analysis_A(D, g, v, pG, "G", P)
    A_C = analysis_A(D, g, v, pC, "C", P)
    B = analysis_B(D, g, v, pG, P)
    nxt = {(True, True): "combine relative dynamics, global price information and selective intervention",
           (True, False): "selective intervention and relative supervision",
           (False, True): "prioritise improving the dynamics representation",
           (False, False): "reconsider representation and available information before further training"}[(A_G["positive"], B["positive"])]
    P(f"\nDecision table: A (G) {'positive' if A_G['positive'] else 'negative'}, B {'positive' if B['positive'] else 'negative'} -> {nxt}")
    json.dump(dict(A_G=A_G, A_C=A_C, B=B, next=nxt), open("results/stage3/analysis_ab.json", "w"), indent=1, default=float)
    Path("results/stage3/analysis_ab.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
