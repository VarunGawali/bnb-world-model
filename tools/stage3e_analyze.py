"""
Stage 3E Step 1 analysis (docs/research/stage3a-plan.md §17-§18, amendments
committed before training). Frozen C / G (3B) and retrained C-rel / G-rel,
3 seeds each, unrestricted (Δ̂ > 0) and thresholded (Δ̂ > τ, τ chosen per seed
on selection 1640-1644). Report on 1645-1649 (exploratory: inspected in 3B,
never used for τ).

    PYTHONPATH=. python tools/stage3e_analyze.py
"""
import json
from pathlib import Path

import numpy as np
import torch

import tools.stage3_train as T

FLOOR = 1e-6
SEL, REP = list(T.SELECT), list(T.REPORT)
CONFIGS = {"C": ("C", ""), "G": ("G", "_hp0.3"), "C-rel": ("Crel", ""), "G-rel": ("Grel", "")}


def L_exact(g):
    return np.log(np.maximum(g[..., 0], FLOOR)) + np.log(np.maximum(g[..., 1], FLOOR))


def stats(sw, dr, inst, insts):
    return {s: dict(net=float(np.where(sw, dr, 0)[inst == s].mean()),
                    gain=float(np.where(sw, np.maximum(dr, 0), 0)[inst == s].mean()),
                    damage=float(np.where(sw, np.maximum(-dr, 0), 0)[inst == s].mean()),
                    cov=float(sw[inst == s].mean())) for s in insts}


def main():
    import sys
    global CONFIGS
    out_txt, out_json = "results/stage3/stage3e_step1.txt", "results/stage3/stage3e_step1.json"
    if "--with-grel2" in sys.argv:          # final sprint S1: add the corrected G-rel2; separate output files
        CONFIGS = {**CONFIGS, "G-rel2": ("Grel2", "")}
        out_txt, out_json = "results/stage4/sprint_s1.txt", "results/stage4/sprint_s1.json"
    torch.set_num_threads(4)
    D = T.load()
    g = dict(np.load(T.DATA))["g"].astype(np.float64)
    v = D["valid"].numpy()
    seed = D["seed"]
    Lt = np.where(v, L_exact(g), -np.inf)
    a3 = {s: float((Lt.max(1) - Lt[:, 0])[seed == s].mean()) for s in SEL + REP}
    rows = {k: np.flatnonzero(np.isin(seed, x)) for k, x in (("sel", SEL), ("rep", REP))}
    R = {}
    for name, (arm, suf) in CONFIGS.items():
        R[name] = []
        for sd in range(3):
            m = T.make(arm); m.load_state_dict(torch.load(T.MODELS / f"{arm}_s{sd}{suf}.pt")); m.eval()
            gp = T.predict(m, D, torch.arange(len(seed)))["gain"].numpy().astype(np.float64)
            Lh = np.where(v, L_exact(gp), -np.inf)
            ch = Lh[:, 1:]
            jh = 1 + np.argmax(ch == ch.max(1, keepdims=True), 1)
            n = np.arange(len(seed))
            dh = Lh[n, jh] - Lh[:, 0]
            dr = Lt[n, jh] - Lt[:, 0]
            # tau on selection: maximise pooled (mean of per-instance) net over 1%-coverage quantiles and 0
            s_ = rows["sel"]
            cands = np.r_[np.quantile(dh[s_], 1 - np.arange(1, 101) / 100), 0.0]
            def sel_net(t):
                sw = dh[s_] > t if t == 0.0 else dh[s_] >= t
                return np.mean([np.where(sw, dr[s_], 0)[seed[s_] == s].mean() for s in SEL])
            nets = [sel_net(t) for t in cands]
            k = int(np.argmax(nets)); tau = float(cands[k])
            out = dict(tau=tau, tau_is_zero=bool(k == len(cands) - 1), sel_net=float(nets[k]),
                       sel_cov=float(((dh[s_] > tau) if k == len(cands) - 1 else (dh[s_] >= tau)).mean()))
            r_ = rows["rep"]
            sw_t = (dh[r_] > tau) if out["tau_is_zero"] else (dh[r_] >= tau)
            out["unres"] = stats(dh[r_] > 0, dr[r_], seed[r_], REP)
            out["thr"] = stats(sw_t, dr[r_], seed[r_], REP)
            # calibration: deciles of predicted advantage on the report set (this seed)
            q = np.quantile(dh[r_], np.linspace(0, 1, 11))
            b = np.clip(np.searchsorted(q, dh[r_], side="right") - 1, 0, 9)
            out["dec_pred"] = [float(dh[r_][b == i].mean()) for i in range(10)]
            out["dec_real"] = [float(dr[r_][b == i].mean()) for i in range(10)]
            # per-instance calibration on switched nodes
            out["switched_pred_real"] = {s: (float(dh[r_][sw_t & (seed[r_] == s)].mean()) if (sw_t & (seed[r_] == s)).any() else np.nan,
                                             float(dr[r_][sw_t & (seed[r_] == s)].mean()) if (sw_t & (seed[r_] == s)).any() else np.nan)
                                         for s in REP}
            out["turnover"] = json.load(open(T.OUT / f"{arm}_s{sd}{suf}.json"))["turnover_mae"]
            R[name].append(out)

    lines = []
    P = lambda x="": (print(x), lines.append(x))
    mi = lambda name, mode, s, key: float(np.mean([o[mode][s][key] for o in R[name]]))   # seed mean, one instance
    rec = lambda name, mode, s: mi(name, mode, s, "net") / a3[s]
    P("Stage 3E Step 1 — offline (report 1645-1649 exploratory; tau per seed on selection 1640-1644)")
    P(f"A-3 regret on report instances: " + " ".join(f"{s}:{a3[s]:.4f}" for s in REP) + f"  mean {np.mean([a3[s] for s in REP]):.4f}\n")
    P("== Net / gain / damage / coverage per parent (3-seed mean, averaged over instances); recovery = mean per-instance net / A-3 regret ==")
    P(f"{'config':8s} {'mode':6s} {'net':>8s} {'gain':>8s} {'damage':>8s} {'cov':>6s} {'recovery':>9s}   per-instance net")
    for name in CONFIGS:
        for mode in ("unres", "thr"):
            f = lambda key: np.mean([mi(name, mode, s, key) for s in REP])
            P(f"{name:8s} {mode:6s} {f('net'):8.4f} {f('gain'):8.4f} {f('damage'):8.4f} {f('cov'):6.3f} "
              f"{100 * np.mean([rec(name, mode, s) for s in REP]):8.1f}%   " + " ".join(f"{mi(name, mode, s, 'net'):+.4f}" for s in REP))
    P("\n== Threshold stability (per seed): tau, selection net, selection coverage, report coverage per instance ==")
    for name in CONFIGS:
        for i, o in enumerate(R[name]):
            P(f"{name:8s} seed {i}: tau {o['tau']:+.3f}{' (=0)' if o['tau_is_zero'] else ''}  sel net {o['sel_net']:.4f}  sel cov {o['sel_cov']:.3f}  "
              f"report cov " + " ".join(f"{s}:{o['thr'][s]['cov']:.2f}" for s in REP) +
              f"  report net {np.mean([o['thr'][s]['net'] for s in REP]):+.4f}")
    P("\n== Per-seed thresholded net / gain / damage on report (averaged over instances) ==")
    for name in CONFIGS:
        P(f"{name:8s} " + "  ".join(f"s{i}: {np.mean([o['thr'][s]['net'] for s in REP]):+.4f}/{np.mean([o['thr'][s]['gain'] for s in REP]):.4f}/"
                                   f"{np.mean([o['thr'][s]['damage'] for s in REP]):.4f}" for i, o in enumerate(R[name])))
    P("\n== Calibration: report-set deciles of predicted advantage, predicted / realised (3-seed mean) ==")
    for name in CONFIGS:
        dp = np.mean([o["dec_pred"] for o in R[name]], 0); dr_ = np.mean([o["dec_real"] for o in R[name]], 0)
        P(f"{name:8s} " + " ".join(f"{a:+.2f}/{b:+.3f}" for a, b in zip(dp, dr_)))
    P("switched nodes, predicted / realised mean Δ per instance (3-seed mean):")
    for name in CONFIGS:
        P(f"{name:8s} " + " ".join(f"{s}:{np.nanmean([o['switched_pred_real'][s][0] for o in R[name]]):+.3f}/"
                                   f"{np.nanmean([o['switched_pred_real'][s][1] for o in R[name]]):+.3f}" for s in REP))

    # ---- pre-registered decisions
    P("\n== Offline gate (§18.5): better rel arm + tau recovers >= 15% and beats its frozen + tau counterpart on >= 4/5 ==")
    gate = {}
    for rel, fro in (("C-rel", "C"), ("G-rel", "G")) + ((("G-rel2", "G"),) if "G-rel2" in CONFIGS else ()):
        r = np.mean([rec(rel, "thr", s) for s in REP])
        wins = sum(mi(rel, "thr", s, "net") > mi(fro, "thr", s, "net") for s in REP)
        gate[rel] = dict(recovery=float(r), wins=int(wins), ok=bool(r >= 0.15 and wins >= 4))
        P(f"  {rel}: recovery {100 * r:.1f}%, beats {fro}+tau on {wins}/5 -> {'PASS' if gate[rel]['ok'] else 'FAIL'}")
    better = max(gate, key=lambda k: gate[k]["recovery"])
    P(f"  better rel arm: {better} -> gate {'PASS' if gate[better]['ok'] else 'FAIL'}")
    att_all = {}
    for gname in ["G-rel"] + (["G-rel2"] if "G-rel2" in CONFIGS else []):
        P(f"\n== World-model attribution (§18.6; thresholded nets): {gname} vs C-rel ==")
        gN = np.mean([mi(gname, "thr", s, "net") for s in REP]); cN = np.mean([mi("C-rel", "thr", s, "net") for s in REP])
        w = sum(mi(gname, "thr", s, "net") > mi("C-rel", "thr", s, "net") for s in REP)
        tg = np.array([np.mean([o["turnover"][str(s)] for o in R[gname]]) for s in REP])
        tc = np.array([np.mean([o["turnover"][str(s)] for o in R["C-rel"]]) for s in REP])
        red = 1 - tg.mean() / tc.mean(); tw = int((tg < tc).sum())
        c1, c2, c3, c4 = gN > 0, gN - cN >= 0.10 * max(cN, 0), w >= 4, (red >= 0.05 and tw >= 4)
        P(f"  {gname} net {gN:+.4f} > 0: {c1}")
        P(f"  {gname} − C-rel = {gN - cN:+.4f} >= 0.10 × max(C-rel {cN:+.4f}, 0) = {0.10 * max(cN, 0):.4f}: {c2}")
        P(f"  {gname} > C-rel on {w}/5 instances (>= 4): {c3}")
        P(f"  turnover: {gname} {tg.mean():.3f} vs C-rel {tc.mean():.3f} ({100 * red:+.1f}%, lower on {tw}/5; needs >= 5%, >= 4/5): {c4}")
        att = bool(c1 and c2 and c3 and c4)
        P(f"  attribution: {'WORLD-MODEL CONTRIBUTION' if att else 'NOT ATTRIBUTED (learned selective strong branching)'}")
        att_all[gname] = dict(att=att, g_net=gN, c_net=cN, wins=w, turnover_red=red, turnover_wins=tw)
    Path(out_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(out_txt).write_text("\n".join(lines) + "\n")
    json.dump(dict(configs=R, a3=a3, gate=gate, better=better, attribution=att_all),
              open(out_json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
