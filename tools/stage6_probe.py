"""
Stage 6 feasibility (world-model-assisted training): what do the frozen Stage 5
EW checkpoints know that DP does not? Forward passes of existing checkpoints and
linear probes only — no training of networks, no solver runs.

    PYTHONPATH=. python tools/stage6_probe.py

T1  information probe: leave-one-instance-out ridge on selection 1640-1644.
    Target: DP's within-node centred log-product residual (true L − DP L).
    Feature sets: DP hidden h (108) | + EW states s'(up,down) | + EW predictions
    (log gains, 6 components) | + random Gaussian projection of the inputs (same width).
T2  correlation of EW and DP centred errors.
T3  ensemble diagnostic: L = L_DP + w·(L_EW − L_DP), w fitted on selection, scored on report.
"""
from bnb_wm.threads import limit
limit()
import json
from pathlib import Path

import numpy as np
import torch

import tools.stage3_train as T
import tools.stage5_train as S5

FLOOR = 1e-6
SEL, REP = list(T.SELECT), list(T.REPORT)


def Lx(g, v):
    return np.where(v, np.log(np.maximum(g[..., 0], FLOOR)) + np.log(np.maximum(g[..., 1], FLOOR)), np.nan)


@torch.no_grad()
def fwd(model, D, rows, bs=512):
    out = {"gain": [], "comp": [], "rep": []}
    for k in range(0, len(rows), bs):
        o = model(S5.batch(D, rows[k:k + bs]))
        for kk in out:
            out[kk].append(o[kk])
    return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}


def ridge_loio(X, y, inst, alpha=10.0):
    r2 = {}
    for s in SEL:
        tr, te = inst != s, inst == s
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-8] = 1
        A = np.c_[(X[tr] - mu) / sd, np.ones(tr.sum())]; B = np.c_[(X[te] - mu) / sd, np.ones(te.sum())]
        R = alpha * np.eye(A.shape[1]); R[-1, -1] = 0
        w = np.linalg.solve(A.T @ A + R, A.T @ y[tr])
        p = B @ w
        r2[s] = float(1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    return r2


def centred(a):
    return a - a.mean(1, keepdims=True)


def main():
    torch.set_num_threads(4)
    D = S5.load_all()
    raw = dict(np.load(T.DATA))
    seed = D["seed"]; v = D["valid"].numpy()
    rows = np.flatnonzero(np.isin(seed, SEL + REP))
    full = v[rows].all(1)
    rows = rows[full]                                   # full parents only (3 valid candidates)
    inst = seed[rows]
    Lt = Lx(raw["g"].astype(np.float64)[rows], v[rows])
    rng = np.random.default_rng(0)
    Xin = D["inp"][torch.as_tensor(rows)].numpy().astype(np.float64)             # (N,3,295)
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("Stage 6 feasibility — information in frozen EW beyond DP (forward passes + linear probes; no training)\n")
    out = {}
    for sd in range(3):
        ew, dp = S5.make("EW"), S5.make("DP")
        ew.load_state_dict(torch.load(S5.MODELS / f"EW_s{sd}.pt")); dp.load_state_dict(torch.load(S5.MODELS / f"DP_s{sd}.pt"))
        ew.eval(); dp.eval()
        E, Dd = fwd(ew, D, rows), fwd(dp, D, rows)
        Le, Ld = Lx(E["gain"], v[rows]), Lx(Dd["gain"], v[rows])
        resid = centred(Lt) - centred(Ld)                                        # DP's centred error (N,3)
        eres = centred(Lt) - centred(Le)
        sel = np.isin(inst, SEL)
        # per-candidate feature blocks (centred within node so probes target candidate-relative information)
        h = centred(Dd["rep"])                                                   # (N,3,108)
        sp = centred(E["rep"].reshape(len(rows), 3, -1))                         # (N,3,176)
        pe = centred(np.concatenate([np.log(np.maximum(E["gain"], FLOOR)), E["comp"].reshape(len(rows), 3, -1)], -1))
        Wr = rng.standard_normal((Xin.shape[-1], sp.shape[-1])) / np.sqrt(Xin.shape[-1])
        rnd = centred(np.tanh(Xin @ Wr))
        flat = lambda a: a[sel].reshape(-1, a.shape[-1])
        y = resid[sel].reshape(-1); ii = np.repeat(inst[sel], 3)
        sets = {"DP h": flat(h), "DP h + EW states": np.c_[flat(h), flat(sp)], "DP h + EW predictions": np.c_[flat(h), flat(pe)],
                "DP h + EW states + predictions": np.c_[flat(h), flat(sp), flat(pe)], "DP h + random (same width as states)": np.c_[flat(h), flat(rnd)]}
        r2 = {k: ridge_loio(X, y, ii) for k, X in sets.items()}
        corr = float(np.corrcoef(resid[sel].ravel(), eres[sel].ravel())[0, 1])
        # ensemble: w on selection, evaluated on report (unrestricted argmax recovery)
        win = np.nanargmax(Lt, 1); n = np.arange(len(rows)); a3 = Lt[n, win] - Lt[:, 0]
        def rec(L, mask):
            ch = np.nanargmax(L, 1); reg = Lt[n, win] - Lt[n, ch]
            return float(np.mean([1 - reg[mask & (inst == s)].mean() / a3[mask & (inst == s)].mean() for s in sorted(set(inst[mask]))]))
        ws = np.linspace(0, 1, 21)
        best_w = ws[int(np.argmax([rec(Ld + w * (Le - Ld), sel) for w in ws]))]
        rp = np.isin(inst, REP)
        out[sd] = dict(r2=r2, corr=corr, best_w=float(best_w), rec_dp=rec(Ld, rp), rec_ew=rec(Le, rp), rec_ens=rec(Ld + best_w * (Le - Ld), rp))
        print("seed", sd, "done", flush=True)
    P("T1 — LOIO ridge R² of DP's centred log-product residual (selection instances; mean over instances, then seeds):")
    for k in out[0]["r2"]:
        vals = [np.mean(list(out[s]["r2"][k].values())) for s in range(3)]
        P(f"  {k:40s} {np.mean(vals):+.4f}   (seeds {', '.join(f'{x:+.4f}' for x in vals)})")
    P(f"\nT2 — corr(DP centred error, EW centred error), selection: {np.mean([out[s]['corr'] for s in range(3)]):.3f}")
    P("\nT3 — ensemble L_DP + w(L_EW − L_DP), w chosen on selection; unrestricted recovery on report (exploratory):")
    for s in range(3):
        o = out[s]
        P(f"  seed {s}: w = {o['best_w']:.2f}; DP {100 * o['rec_dp']:.1f}%, EW {100 * o['rec_ew']:.1f}%, ensemble {100 * o['rec_ens']:.1f}%")
    Path("results/stage6").mkdir(parents=True, exist_ok=True)
    Path("results/stage6/feasibility_probe.txt").write_text("\n".join(lines) + "\n")
    json.dump(out, open("results/stage6/feasibility_probe.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
