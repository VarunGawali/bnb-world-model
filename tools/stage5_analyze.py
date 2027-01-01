"""
Stage 5 offline analysis (docs/research/stage5-economic-transition.md §4, §6 A-F; frozen before training).

    PYTHONPATH=. python tools/stage5_analyze.py

Unit = instance (report 1645-1649, exploratory); per-instance metric per seed, mean over 3 seeds.
"""
import json
from pathlib import Path

import numpy as np
import torch

import tools.stage3_train as T

PREDS = Path("checkpoints/stage5/preds")
ARMS = ("EW", "EWagg", "DP")
FLOOR, EPS = 1e-6, 1e-3
SEL, REP = list(T.SELECT), list(T.REPORT)


def Lx(g, v):
    return np.where(v, np.log(np.maximum(g[..., 0], FLOOR)) + np.log(np.maximum(g[..., 1], FLOOR)), -np.inf)


def main():
    D = T.load()
    raw = dict(np.load(T.DATA))
    seed_all = D["seed"]; v_all = D["valid"].numpy()
    g_all = raw["g"].astype(np.float64); comp_all = raw["comp"].astype(np.float64)
    turn_all = D["turn"]
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    res = {}
    for arm in ARMS:
        res[arm] = []
        for sd in range(3):
            z = dict(np.load(PREDS / f"{arm}_s{sd}.npz"))
            rows = z["rows"]; v = v_all[rows]; g = g_all[rows]; inst = seed_all[rows]; comp = comp_all[rows]
            Lt = Lx(g, v); n = np.arange(len(rows)); win = np.argmax(Lt, 1); a3 = Lt[n, win] - Lt[:, 0]
            out = {}
            for mode in ("normal", "shuffle", "parent"):
                if f"gain_{mode}" not in z:
                    continue
                gp = z[f"gain_{mode}"].astype(np.float64)
                Lh = Lx(gp, v)
                # challenger advantage for the selective controller
                ch = Lh[:, 1:]; jh = 1 + np.argmax(ch == ch.max(1, keepdims=True), 1)
                dh = Lh[n, jh] - Lh[:, 0]; dr = Lt[n, jh] - Lt[:, 0]
                s_ = np.isin(inst, SEL); r_ = np.isin(inst, REP)
                cands = np.r_[np.quantile(dh[s_], 1 - np.arange(1, 101) / 100), 0.0]
                nets = [np.mean([np.where((dh[s_] > t) if t == 0 else (dh[s_] >= t), dr[s_], 0)[inst[s_] == s].mean() for s in SEL]) for t in cands]
                kk = int(np.argmax(nets)); tau = float(cands[kk]); zero = kk == len(cands) - 1
                swr = (dh > tau) if zero else (dh >= tau)
                chu = np.argmax(Lh == Lh.max(1, keepdims=True), 1)
                regu = Lt[n, win] - Lt[n, chu]
                m = {}
                for s in REP:
                    k = inst == s
                    full = v[k].all(1)
                    # claim 1a: centred down-child log-gain RMSE
                    ld, lt = np.log(gp[k][full][..., 1] + EPS), np.log(g[k][full][..., 1] + EPS)
                    e = (ld - ld.mean(1, keepdims=True)) - (lt - lt.mean(1, keepdims=True))
                    # claim 1b: down-child global component MAE (other rows, R)
                    cp = z[f"comp_{mode}"][k][..., 1, :].astype(np.float64); ct = comp[k][..., 1, :]
                    Rt = ct[..., 2] + ct[..., 3] if ct.shape[-1] == 4 else ct[..., 2]
                    vk = v[k]
                    mae_o = np.abs(cp[..., 1] - ct[..., 1])[vk].mean(); mae_r = np.abs(cp[..., 2] - Rt)[vk].mean()
                    m[s] = dict(c1a=float(np.sqrt((e ** 2).mean())), c1b=float((mae_o + mae_r) / 2),
                                net_thr=float(np.where(swr, dr, 0)[k].mean()), net_unres=float(np.where(dh > 0, dr, 0)[k].mean()),
                                rec_unres=float(1 - regu[k].mean() / a3[k].mean()), a3=float(a3[k].mean()),
                                cov=float(swr[k].mean()))
                    if f"rem_{mode}" in z:
                        m[s]["rem_share"] = float((z[f"rem_{mode}"][k] / np.maximum(gp[k][..., 1], 1e-9))[vk].mean())
                out[mode] = dict(per=m, tau=tau, sel_net=float(nets[kk]))
            # claim 1c: turnover probe (same protocol as §11)
            fr, rp = z["probe_fit_rows"], z["probe_rep_rows"]
            def Z(rep, rr):
                rep = rep.astype(np.float64)
                if rep.ndim == 3:                                           # DP: per-candidate hidden -> both sides
                    rep = np.repeat(rep[:, :, None, :], 2, 2)
                inp = D["inp"][torch.as_tensor(rr)]
                phi = T.phi_of(inp).numpy()
                oh = np.zeros(rep.shape[:3] + (2,)); oh[:, :, 0, 0] = 1; oh[:, :, 1, 1] = 1
                X = np.concatenate([rep * oh[..., :1], rep * oh[..., 1:], oh, phi], -1)
                vv = v_all[rr][:, :, None].repeat(2, 2)
                return X[vv], turn_all[rr][vv], np.broadcast_to(seed_all[rr][:, None, None], vv.shape)[vv]
            Xf, yf, _ = Z(z["probe_rep_fit"], fr); Xr, yr, sr = Z(z["probe_rep_rep"], rp)
            mu, sdv = Xf.mean(0), Xf.std(0); sdv[sdv < 1e-8] = 1
            Xf = np.c_[(Xf - mu) / sdv, np.ones(len(Xf))]; Xr = np.c_[(Xr - mu) / sdv, np.ones(len(Xr))]
            Rg = np.eye(Xf.shape[1]); Rg[-1, -1] = 0
            beta = np.linalg.solve(Xf.T @ Xf + Rg, Xf.T @ yf)
            ae = np.abs(Xr @ beta - yr)
            out["turn"] = {int(s): float(ae[sr == s].mean()) for s in REP}
            res[arm].append(out)

    def inst(arm, key, mode="normal"):
        return np.array([np.mean([r[mode]["per"][s][key] for r in res[arm]]) for s in REP])

    P("Stage 5 — offline results (report 1645-1649, exploratory; unit = instance; 3-seed means)\n")
    for arm in ARMS:
        a3 = inst(arm, "a3")
        P(f"{arm:6s} unrestricted recovery {100 * inst(arm, 'rec_unres').mean():5.1f}% | thresholded net {inst(arm, 'net_thr').mean():+.4f} "
          f"(recovery {100 * np.mean(inst(arm, 'net_thr') / a3):.1f}%, cov {inst(arm, 'cov').mean():.2f}) | 1a {inst(arm, 'c1a').mean():.4f} | "
          f"1b {inst(arm, 'c1b').mean():.4f} | turnover MAE {np.mean([np.mean([r['turn'][s] for r in res[arm]]) for s in REP]):.3f}"
          + (f" | rem share {inst(arm, 'rem_share').mean():.3f}" if arm != "DP" else ""))
        P("        taus " + ", ".join(f"{r['normal']['tau']:+.3f}" for r in res[arm]) + " | per-instance thr net " + " ".join(f"{x:+.4f}" for x in inst(arm, "net_thr")))
    P("\n== Claim 1 (EW vs DP) ==")
    c1 = {}
    for key, nm in (("c1a", "1a down-child centred log-gain RMSE"), ("c1b", "1b down-child global component MAE")):
        e, d = inst("EW", key), inst("DP", key)
        ok = e.mean() <= 0.95 * d.mean() and (e < d).sum() >= 4
        c1[key] = ok
        P(f"  {nm}: EW {e.mean():.4f} vs DP {d.mean():.4f} ({100 * (1 - e.mean() / d.mean()):+.1f}%), EW lower on {(e < d).sum()}/5 -> {'PASS' if ok else 'FAIL'}")
    te = np.array([np.mean([r["turn"][s] for r in res["EW"]]) for s in REP]); td = np.array([np.mean([r["turn"][s] for r in res["DP"]]) for s in REP])
    ok1c = te.mean() <= 0.95 * td.mean() and (te < td).sum() >= 4
    P(f"  1c turnover probe (reported separately): EW {te.mean():.3f} vs DP {td.mean():.3f} ({100 * (1 - te.mean() / td.mean()):+.1f}%), lower on {(te < td).sum()}/5 -> {'PASS' if ok1c else 'FAIL'}")
    claim1 = c1["c1a"] and c1["c1b"]
    P(f"  claim 1 (1a and 1b): {'PASS' if claim1 else 'FAIL'}")
    P("\n== Claim 2 offline (thresholded net; EW vs DP) ==")
    e, d = inst("EW", "net_thr"), inst("DP", "net_thr")
    ok2 = e.mean() > 0 and e.mean() - d.mean() >= 0.10 * max(d.mean(), 0) and (e > d).sum() >= 4
    P(f"  EW {e.mean():+.4f} vs DP {d.mean():+.4f}; EW − DP {e.mean() - d.mean():+.4f} (need >= {0.10 * max(d.mean(), 0):.4f}); EW > DP on {(e > d).sum()}/5 -> {'PASS' if ok2 else 'FAIL'}")
    ea = inst("EWagg", "net_thr")
    P(f"  EW vs EW-agg (entity labels): {e.mean():+.4f} vs {ea.mean():+.4f}; EW better on {(e > ea).sum()}/5")
    P("\n== Transition ablation (diagnostic; EW) ==")
    for mode in ("normal", "shuffle", "parent"):
        P(f"  {mode:8s} unrestricted recovery {100 * inst('EW', 'rec_unres', mode).mean():5.1f}%  1a {inst('EW', 'c1a', mode).mean():.4f}  1b {inst('EW', 'c1b', mode).mean():.4f}")
    P(f"\nResidual scalar share of ĝ↓ (EW): {inst('EW', 'rem_share').mean():.3f} (flag if > 0.5)")
    gate = "solver confirmation" if (claim1 and ok2) else "STOP (no solver runs per stop rules)"
    P(f"\nDecision: claim 1 {'pass' if claim1 else 'fail'}, claim 2 offline {'pass' if ok2 else 'fail'} -> {gate}")
    Path("results/stage5").mkdir(parents=True, exist_ok=True)
    Path("results/stage5/offline_report.txt").write_text("\n".join(lines) + "\n")
    json.dump(res, open("results/stage5/offline_results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
