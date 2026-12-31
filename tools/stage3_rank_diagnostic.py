"""
Stage 3B post-hoc ranking diagnostic — EXPLORATORY, not part of the
pre-registered results (docs/research/stage3a-plan.md §13).

    PYTHONPATH=. python tools/stage3_rank_diagnostic.py > results/stage3/rank_diagnostic.txt

Existing checkpoints and saved data only (no retraining, no probes). Arms B-G,
3 seeds each (F/G at the selected hp 0.3). Every metric is computed per instance,
averaged over seeds, then aggregated over instances, by split (train 1600-1639,
selection 1640-1644, report 1645-1649) and trajectory (A-3 = even seed, SB3 = odd).

Magnitude uses the exact scoring rule: m = log(max(g_up,1e-6) max(g_down,1e-6)) / 2
(true and predicted), so ordering by m is exactly the controller's ordering.
"""
import json
from pathlib import Path

import numpy as np
import torch

import tools.stage3_train as T

SPLITS = {"train": T.TRAIN, "select": T.SELECT, "report": T.REPORT}
ARMS = {"B": "", "C": "", "D": "", "E": "", "F": "_hp0.3", "G": "_hp0.3"}
FLOOR = 1e-6


def m_exact(g):
    return 0.5 * (np.log(np.maximum(g[..., 0], FLOOR)) + np.log(np.maximum(g[..., 1], FLOOR)))


def inst_metrics(mt, mp, v, win, logP, a3reg, comp_t=None, comp_p=None, ordinal_only=False):
    """Metrics for one instance. mt, mp: (n, 3) true / predicted m (mp = score for B)."""
    n = len(mt)
    out = {}
    full = v.all(1)
    idx = np.arange(n)
    # choice: argmax predicted, ties by rank
    s = np.where(v, mp, -np.inf)
    ch = np.argmax(s == s.max(1, keepdims=True), 1)
    reg = logP[idx, win] - logP[idx, ch]
    out["regret"] = reg.mean()
    out["regret_a3"] = a3reg.mean()
    out["agree"] = (ch == win).mean()
    # 4. improvement where A-3 was wrong vs damage where A-3 was right (per node, averaged over all nodes)
    wrong = win != 0
    out["frac_a3_wrong"] = wrong.mean()
    out["frac_switched"] = (ch != 0).mean()
    out["gain_on_a3_wrong"] = np.where(wrong, a3reg - reg, 0).mean()
    out["damage_on_a3_right"] = np.where(~wrong, reg, 0).mean()
    out["fixed_frac_of_wrong"] = (ch[wrong] == win[wrong]).mean() if wrong.any() else np.nan
    out["broken_frac_of_right"] = (ch[~wrong] != 0).mean() if (~wrong).any() else np.nan
    # 2. pairwise ordering
    pa, pb = [0, 0, 1], [1, 2, 2]
    dt = mt[:, pa] - mt[:, pb]
    dp = mp[:, pa] - mp[:, pb]
    ok = v[:, pa] & v[:, pb] & (np.abs(dt) > 1e-9)
    out["pair_acc"] = ((dp > 0) == (dt > 0))[ok].mean()
    out["pair_acc_a3"] = (dt > 0)[ok].mean()                        # A-3 orders by rank: a < b means a preferred
    if not ordinal_only:
        out["pair_diff_mae"] = np.abs(dp - dt)[ok].mean()
        out["pair_diff_true_mae"] = np.abs(dt)[ok].mean()           # error of predicting "no difference"
        # 1. shared vs centred magnitude error (full parents)
        e = (mp - mt)[full]
        sh = e.mean(1, keepdims=True)
        out["m_mae"] = np.abs(e).mean()
        out["m_rmse"] = np.sqrt((e ** 2).mean())
        out["shared_rmse"] = np.sqrt((sh ** 2).mean())
        out["centred_rmse"] = np.sqrt(((e - sh) ** 2).mean())
        out["true_centred_sd"] = np.sqrt(((mt[full] - mt[full].mean(1, keepdims=True)) ** 2).mean())
        c = mp[full] - mp[full].mean(1, keepdims=True); ct = mt[full] - mt[full].mean(1, keepdims=True)
        out["centred_corr"] = np.corrcoef(c.ravel(), ct.ravel())[0, 1]
    # 3. by true winner margin (quartile labels assigned globally, passed via logP ordering)
    srt = np.sort(np.where(v, logP, -np.inf), 1)
    out["_margin"] = srt[:, -1] - srt[:, -2]
    out["_reg"] = reg; out["_a3reg"] = a3reg; out["_agree"] = (ch == win)
    # 6. G components, centred within node (per direction), raw gain units
    if comp_p is not None:
        f = full
        ec = comp_p[f] - comp_t[f]                                  # (n, 3, 2, 3)
        ecc = ec - ec.mean(1, keepdims=True)
        tc = comp_t[f] - comp_t[f].mean(1, keepdims=True)
        tot = ecc.sum(-1)
        vt = (tot ** 2).mean()
        out["comp_centred_mae"] = np.abs(ecc).mean((0, 1, 2)).tolist()
        out["comp_true_centred_sd"] = np.sqrt((tc ** 2).mean((0, 1, 2))).tolist()
        out["comp_share_of_centred_total_err"] = [float((ecc[..., k] * tot).mean() / vt) for k in range(3)]
        out["comp_centred_r2"] = [float(1 - (ecc[..., k] ** 2).mean() / (tc[..., k] ** 2).mean()) for k in range(3)]
    return out


def main():
    torch.set_num_threads(4)
    D = T.load()
    raw = dict(np.load(T.DATA))
    g = raw["g"].astype(np.float64)
    comp_raw = raw["comp"].astype(np.float64)                       # unscaled components (gain units)
    seed = D["seed"]
    v = D["valid"].numpy()
    win = D["win"].numpy(); logP = D["logP"].numpy().astype(np.float64)
    a3reg = D["regret_a3"]
    mt = m_exact(g)
    insts = sorted(set(seed.tolist()))
    rows_of = {s: np.flatnonzero(seed == s) for s in insts}
    res = {}                                                        # res[arm][inst] = list over seeds of metric dicts
    allrows = torch.arange(len(seed))
    for arm, suf in ARMS.items():
        res[arm] = {s: [] for s in insts}
        for sd in range(3):
            mod = T.make(arm)
            mod.load_state_dict(torch.load(T.MODELS / f"{arm}_s{sd}{suf}.pt")); mod.eval()
            o = T.predict(mod, D, allrows)
            if arm == "B":
                mp = o["score"].numpy().astype(np.float64)
            else:
                mp = m_exact(o["gain"].numpy().astype(np.float64))
            cp = o["comp"].numpy().astype(np.float64) if arm == "G" else None
            for s in insts:
                r = rows_of[s]
                res[arm][s].append(inst_metrics(mt[r], mp[r], v[r], win[r], logP[r], a3reg[r],
                                                comp_raw[r] if arm == "G" else None, cp[r] if cp is not None else None,
                                                ordinal_only=(arm == "B")))
        print(f"[{arm} done]", flush=True)

    # margin quartiles: global thresholds from the reporting set's true winner margins
    rep_rows = np.flatnonzero(np.isin(seed, T.REPORT))
    srt = np.sort(np.where(v, logP, -np.inf), 1)
    marg_all = srt[:, -1] - srt[:, -2]
    qs = np.quantile(marg_all[rep_rows], [0.25, 0.5, 0.75])

    def agg(arm, key, group):
        vals = [np.nanmean([m[key] for m in res[arm][s]]) for s in group if s in res[arm]]
        return float(np.mean(vals)), vals

    def groups(split):
        ss = list(SPLITS[split])
        return {"all": ss, "A-3 traj": [s for s in ss if s % 2 == 0], "SB3 traj": [s for s in ss if s % 2 == 1]}

    out = {"margin_quartiles": qs.tolist()}
    P = print
    P("Stage 3B post-hoc ranking diagnostic — EXPLORATORY (not pre-registered)")
    P("Per-instance metrics averaged over 3 seeds, then over instances. F, G at hp 0.3.")
    P("m = half log of the exact SB3 product (floor 1e-6), true and predicted.\n")

    P("== 5. Regret by split (generalisation) — product regret, log units ==")
    P(f"{'arm':4s} " + " ".join(f"{sp + ' ' + g:>16s}" for sp in SPLITS for g in ("all",)) + "   (A-3: " +
      ", ".join(f"{sp} {agg('C', 'regret_a3', list(SPLITS[sp]))[0]:.4f}" for sp in SPLITS) + ")")
    for arm in ARMS:
        P(f"{arm:4s} " + " ".join(f"{agg(arm, 'regret', list(SPLITS[sp]))[0]:16.4f}" for sp in SPLITS) +
          "   recovered: " + ", ".join(f"{sp} {100 * (1 - agg(arm, 'regret', list(SPLITS[sp]))[0] / agg(arm, 'regret_a3', list(SPLITS[sp]))[0]):.1f}%" for sp in SPLITS))
    out["regret_by_split"] = {arm: {sp: agg(arm, "regret", list(SPLITS[sp]))[0] for sp in SPLITS} for arm in ARMS}

    for split in ("report", "train"):
        for gname, grp in groups(split).items():
            P(f"\n######## split = {split}, {gname} (instances: {len(grp)}) ########")
            P("== 1. Magnitude error: shared node-level vs within-node centred (RMSE, full parents) ==")
            P(f"{'arm':4s} {'m RMSE':>7s} {'shared':>7s} {'centred':>8s} {'true centred sd':>16s} {'centred corr':>13s}")
            for arm in "CDEFG":
                f = lambda k: agg(arm, k, grp)[0]
                P(f"{arm:4s} {f('m_rmse'):7.3f} {f('shared_rmse'):7.3f} {f('centred_rmse'):8.3f} {f('true_centred_sd'):16.3f} {f('centred_corr'):13.3f}")
            P("== 2. Pairwise ordering (pairs with distinct true m) ==")
            P(f"{'arm':4s} {'pair acc':>9s} {'A-3 acc':>8s} {'diff MAE':>9s} {'|true diff|':>12s}")
            for arm in ARMS:
                f = lambda k: agg(arm, k, grp)[0]
                P(f"{arm:4s} {f('pair_acc'):9.3f} {f('pair_acc_a3'):8.3f} " +
                  (f"{f('pair_diff_mae'):9.3f} {f('pair_diff_true_mae'):12.3f}" if arm != "B" else f"{'—':>9s} {'—':>12s}"))
            P("== 4. Corrections vs damage (per node, averaged over all nodes; log units) ==")
            P(f"{'arm':4s} {'A-3 wrong':>9s} {'switched':>9s} {'fixed/wrong':>11s} {'broken/right':>12s} {'gain':>8s} {'damage':>8s} {'net':>8s}")
            for arm in ARMS:
                f = lambda k: agg(arm, k, grp)[0]
                P(f"{arm:4s} {f('frac_a3_wrong'):9.3f} {f('frac_switched'):9.3f} {f('fixed_frac_of_wrong'):11.3f} {f('broken_frac_of_right'):12.3f} "
                  f"{f('gain_on_a3_wrong'):8.4f} {f('damage_on_a3_right'):8.4f} {f('gain_on_a3_wrong') - f('damage_on_a3_right'):+8.4f}")
            P(f"== 3. Regret by true SB3 winner margin quartile (report-set thresholds {', '.join(f'{q:.3f}' for q in qs)}) ==")
            edges = [-np.inf, *qs, np.inf]
            P(f"{'arm':4s} " + " ".join(f"{'Q' + str(i + 1) + ' arm/A-3/agree':>22s}" for i in range(4)))
            for arm in ARMS:
                cells = []
                for i in range(4):
                    ra, rb, ag = [], [], []
                    for s in grp:
                        for m in res[arm][s]:
                            k = (m["_margin"] > edges[i]) & (m["_margin"] <= edges[i + 1])
                            if k.any():
                                ra.append(m["_reg"][k].mean()); rb.append(m["_a3reg"][k].mean()); ag.append(m["_agree"][k].mean())
                    cells.append(f"{np.mean(ra):.3f}/{np.mean(rb):.3f}/{np.mean(ag):.2f}")
                P(f"{arm:4s} " + " ".join(f"{c:>22s}" for c in cells))
            P("== 6. G components, within-node centred error (gain units; per direction) ==")
            names = ["own rows", "other rows", "R+ + R-"]
            cm = np.mean([np.mean([m["comp_centred_mae"] for m in res["G"][s]], 0) for s in grp], 0)
            ts = np.mean([np.mean([m["comp_true_centred_sd"] for m in res["G"][s]], 0) for s in grp], 0)
            shr = np.mean([np.mean([m["comp_share_of_centred_total_err"] for m in res["G"][s]], 0) for s in grp], 0)
            r2 = np.mean([np.mean([m["comp_centred_r2"] for m in res["G"][s]], 0) for s in grp], 0)
            for k in range(3):
                P(f"  {names[k]:10s} centred MAE {cm[k]:.4f}  true centred sd {ts[k]:.4f}  centred R² {r2[k]:+.3f}  "
                  f"share of centred total error {100 * shr[k]:5.1f}%")
    # per-instance report-set values for the record
    out["per_instance_report"] = {arm: {str(s): {k: float(np.nanmean([m[k] for m in res[arm][s]]))
                                                 for k in res[arm][s][0] if not k.startswith("_") and not isinstance(res[arm][s][0][k], list)}
                                        for s in T.REPORT} for arm in ARMS}
    Path("results/stage3").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/stage3/rank_diagnostic.json", "w"), indent=1)


if __name__ == "__main__":
    main()
