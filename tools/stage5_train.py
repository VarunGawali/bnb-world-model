"""
Stage 5 training (docs/research/stage5-economic-transition.md §1-§6; frozen).

    PYTHONPATH=. python tools/stage5_train.py all --workers 3
    PYTHONPATH=. python tools/stage5_train.py train --arm EW --seed 0

Arms: EW (economic world model), EWagg (EW without entity labels), DP (matched direct predictor).
Outputs: checkpoints/stage5/models/<arm>_s<seed>.pt, results/stage5/train/<arm>_s<seed>.json,
         checkpoints/stage5/preds/<arm>_s<seed>.npz (predictions on selection + report rows,
         transition-ablation predictions for EW/EWagg, probe representations).
"""
from bnb_wm.threads import limit
limit()
import argparse, json, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import tools.stage3_train as T

FEAT = Path("checkpoints/stage5")
MODELS, PREDS, OUT = FEAT / "models", FEAT / "preds", Path("results/stage5/train")
EPS, FLOOR = 1e-3, 1e-6
BETA, LAM_ENT = 0.3, 0.3
LR, BATCH, EPOCHS, PATIENCE = 1e-3, 128, 20, 4
HL, ZD, HE, H_DP = 88, 8, 32, 108
NPROBE = 20000


# ------------------------------------------------------------------ data
def load_all():
    D = T.load()
    raw = dict(np.load(T.DATA))
    seeds = sorted(set(D["seed"].tolist()))
    parts = {k: [] for k in ("rows_base", "rows_mask", "rows_cand", "cols", "lab_row", "lab_col", "lab_res")}
    for s in seeds:
        f = np.load(FEAT / f"feat_{s}.npz")
        for k in parts:
            parts[k].append(f[k])
    E = {k: np.concatenate(v) for k, v in parts.items()}
    tr = np.isin(D["seed"], T.TRAIN)
    # entity feature transforms + training-set normalisation
    rb, rc, co = E["rows_base"].astype(np.float32), E["rows_cand"].astype(np.float32), E["cols"].astype(np.float32)
    y_raw = rb[..., 0].copy()
    absr_raw, cap_raw = co[..., 5].copy(), co[..., 4].copy()
    rb[..., 1] = np.log1p(np.maximum(rb[..., 1], 0)); rc[..., 1] = np.log1p(np.maximum(rc[..., 1], 0))
    co[..., 2] = np.log1p(np.maximum(co[..., 2], 0)); co[..., 3] = np.log1p(np.maximum(co[..., 3], 0))
    m = E["rows_mask"][tr]
    rbm, rbs = rb[tr][m].mean(0), rb[tr][m].std(0) + 1e-6
    rcv = rc[tr][np.broadcast_to(m[:, None, :], rc[tr].shape[:3])]
    rcm, rcs = rcv.mean(0), rcv.std(0) + 1e-6
    com, cos_ = co[tr].reshape(-1, 6).mean(0), co[tr].reshape(-1, 6).std(0) + 1e-6
    rb = (rb - rbm) / rbs; rc = (rc - rcm) / rcs; co = (co - com) / cos_
    lr_ = E["lab_row"][tr]; sig_s = float(np.nanstd(lr_[np.broadcast_to(m[:, None, :], lr_.shape)])) + 1e-6
    sig_R = float(np.nanstd(E["lab_res"][tr])) + 1e-6
    cs = np.array(D["comp_sd"], np.float32)
    t16 = lambda a: torch.as_tensor(np.ascontiguousarray(a.astype(np.float16)))
    D.update(rows_base=t16(rb), rows_cand=t16(rc), cols=t16(co), rows_mask=torch.as_tensor(E["rows_mask"]),
             y_raw=t16(y_raw), absr_raw=t16(absr_raw), cap_raw=t16(cap_raw),
             lab_row=t16(E["lab_row"]), lab_col=t16(E["lab_col"]), lab_res=torch.as_tensor(E["lab_res"]),
             comp_raw=torch.as_tensor(raw["comp"].astype(np.float32)), cs=torch.as_tensor(cs), sig_s=sig_s, sig_R=sig_R,
             xj=torch.as_tensor(np.nan_to_num(raw["X"][..., 0]) * 0))   # placeholder (x_j comes from S features below)
    # x_j = structural feature 0 (unnormalised) of each candidate
    D["xj_raw"] = torch.as_tensor(raw["S"][..., 0].astype(np.float32))
    return D


def batch(D, idx):
    i = torch.as_tensor(idx)
    f = lambda k: D[k][i].float()
    xj = D["xj_raw"][i]                                              # (B,3)
    rb, rc = f("rows_base"), f("rows_cand")                            # (B,P,3), (B,3,P,3)
    B, _, P, _ = rc.shape
    rows = torch.cat([rb[:, None].expand(-1, 3, -1, -1), rc, xj[:, :, None, None].expand(-1, -1, P, 1)], -1)   # (B,3,P,7)
    co = f("cols")
    cols = torch.cat([co, xj[:, :, None, None].expand(-1, -1, co.shape[2], 1)], -1)                           # (B,3,K,7)
    return dict(inp=D["inp"][i], rows=rows, rmask=D["rows_mask"][i][:, None, :].expand(-1, 3, -1), cols=cols,
                y=f("y_raw")[:, None, :].expand(-1, 3, -1), inc=(D["rows_cand"][i][..., 0].float() > 0),
                inc_raw=None, absr=f("absr_raw"), cap=f("cap_raw"))


# ------------------------------------------------------------------ models
class EW(nn.Module):
    def __init__(self):
        super().__init__()
        self.lat = T.Latent(ncomp=3)
        self.proj = nn.Linear(HL, ZD)
        self.row = nn.Sequential(nn.Linear(7 + ZD, HE), nn.ReLU(), nn.Linear(HE, 1))
        self.col = nn.Sequential(nn.Linear(7 + ZD, HE), nn.ReLU(), nn.Linear(HE, 1))
        self.rem = nn.Linear(HL, 1)

    def states(self, inp):
        L = self.lat
        s = L.enc(inp[..., :T.NSH])
        phi = T.phi_of(inp)
        e = L.act.expand(*s.shape[:2], 2, HL)
        S_ = s[:, :, None, :].expand(-1, -1, 2, -1)
        h = torch.relu(L.T1(torch.cat([S_, e], -1)) + L.Tphi(phi))
        return s, L.ln(S_ + L.T2(h))

    def forward(self, b, state_mode="normal"):
        s, s2 = self.states(b["inp"])
        if state_mode == "shuffle":                                  # fixed derangement of candidates within the node
            s2 = s2[:, [1, 2, 0]]
        elif state_mode == "parent":
            s2 = s[:, :, None, :].expand(-1, -1, 2, -1)
        cu = Fn.softplus(self.lat.dec(s2[:, :, 0]))                  # up: 3 components (raw units)
        z = self.proj(s2[:, :, 1])                                   # down: state projection
        rows, cols = b["rows"], b["cols"]
        zr = z[:, :, None, :].expand(-1, -1, rows.shape[2], -1)
        sl = Fn.softplus(self.row(torch.cat([rows, zr], -1)))[..., 0] * b["rmask"]
        er = b["y"] * sl
        own = (er * b["inc"]).sum(-1); other = (er * ~b["inc"]).sum(-1)
        zc = z[:, :, None, :].expand(-1, -1, cols.shape[2], -1)
        mv = torch.sigmoid(self.col(torch.cat([cols, zc], -1)))[..., 0] * b["cap"]
        rem = Fn.softplus(self.rem(s2[:, :, 1]))[..., 0]
        Rc = (b["absr"] * mv).sum(-1) + rem
        cd = torch.stack([own, other, Rc], -1)
        comp = torch.stack([cu, cd], 2)                              # (B,3,2,3)
        gain = comp.sum(-1)
        return dict(gain=gain, lg=torch.log(gain + EPS), comp=comp, slack=sl, move=mv, rem=rem, rep=s2)


class DP(nn.Module):
    def __init__(self):
        super().__init__()
        self.rt = nn.Sequential(nn.Linear(7, HE), nn.ReLU())
        self.ct = nn.Sequential(nn.Linear(7, HE), nn.ReLU())
        self.body = nn.Sequential(nn.Linear(T.NX + len(T.USE) + 5 * HE, H_DP), nn.ReLU(), nn.Linear(H_DP, H_DP), nn.ReLU())
        self.head = nn.Linear(H_DP, 2)
        self.aux = nn.Linear(H_DP, 6)

    def forward(self, b, state_mode="normal"):
        hr = self.rt(b["rows"]) * b["rmask"][..., None]
        n = b["rmask"].sum(-1, keepdim=True).clamp_min(1)
        pr = torch.cat([(hr * b["y"][..., None]).sum(2), hr.sum(2) / n, (hr * b["inc"][..., None]).sum(2)], -1)
        hc = self.ct(b["cols"])
        pc = torch.cat([(hc * b["absr"][..., None]).sum(2), hc.mean(2)], -1)
        h = self.body(torch.cat([b["inp"], pr, pc], -1))
        y = self.head(h)
        m, a = y[..., 0], y[..., 1]
        lg = torch.stack([m - a, m + a], -1)
        comp = Fn.softplus(self.aux(h)).view(*h.shape[:2], 2, 3)
        return dict(gain=(lg.exp() - EPS).clamp_min(0), lg=lg, m=m, a=a, comp=comp, rep=h)


def make(arm):
    return DP() if arm == "DP" else EW()


# ------------------------------------------------------------------ loss / eval
def loss_fn(arm, o, D, idx, b):
    i = torch.as_tensor(idx)
    v = D["valid"][i]; lg_t = D["lg"][i]; vf = v.float()
    e = (o["lg"].sum(-1) - lg_t.sum(-1)) * vf
    nn_ = vf.sum(1, keepdim=True).clamp_min(1)
    L = (((e - e.sum(1, keepdim=True) / nn_) * vf) ** 2).sum() / vf.sum().clamp_min(1)
    if arm == "DP":
        L = L + T.huber(o["m"], lg_t.mean(-1), v) + T.huber(o["a"], (lg_t[..., 1] - lg_t[..., 0]) / 2, v)
    else:
        L = L + T.huber(o["lg"], lg_t, v)
    cs = D["cs"]
    L = L + BETA * T.huber(o["comp"] / cs, D["comp_raw"][i] / cs, v)
    if arm == "EW":
        lr_ = D["lab_row"][i].float(); ok = torch.isfinite(lr_) & b["rmask"]
        if ok.any():
            L = L + LAM_ENT * Fn.smooth_l1_loss(o["slack"][ok] / D["sig_s"], lr_[ok] / D["sig_s"])
            lc = D["lab_col"][i].float(); okc = torch.isfinite(lc)
            L = L + LAM_ENT * Fn.smooth_l1_loss(o["move"][okc], lc[okc])
            lrs = D["lab_res"][i]; okr = torch.isfinite(lrs)
            L = L + LAM_ENT * Fn.smooth_l1_loss(o["rem"][okr] / D["sig_R"], lrs[okr] / D["sig_R"])
    return L


@torch.no_grad()
def predict(model, D, rows, state_mode="normal", bs=512):
    outs = []
    for k in range(0, len(rows), bs):
        r = rows[k:k + bs]
        o = model(batch(D, r), state_mode)
        outs.append({kk: o[kk] for kk in ("gain", "comp", "rem", "rep") if kk in o})
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def sel_regret(D, rows, gain):
    v = D["valid"][torch.as_tensor(rows)]
    g = gain.double()
    s = (torch.log(g[..., 0].clamp_min(FLOOR)) + torch.log(g[..., 1].clamp_min(FLOOR))).masked_fill(~v, -float("inf"))
    mx = s.max(1, keepdim=True).values
    ch = torch.argmax((s == mx).int() * torch.arange(3, 0, -1), 1)
    lp = D["logP"][torch.as_tensor(rows)]
    n = torch.arange(len(rows))
    reg = (lp[n, D["win"][torch.as_tensor(rows)]] - lp[n, ch]).numpy()
    sd = D["seed"][rows]
    return float(np.mean([reg[sd == s].mean() for s in sorted(set(sd.tolist()))]))


def train(arm, seed, D):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(arm)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tr = np.flatnonzero(np.isin(D["seed"], T.TRAIN)); se = np.flatnonzero(np.isin(D["seed"], T.SELECT))
    rng = np.random.default_rng(seed)
    best, state, bad, hist = np.inf, None, 0, []
    for ep in range(EPOCHS):
        model.train(); perm = rng.permutation(tr); tl = 0.0; t0 = time.time()
        for k in range(0, len(perm), BATCH):
            idx = perm[k:k + BATCH]
            b = batch(D, idx)
            o = model(b)
            L = loss_fn(arm, o, D, idx, b)
            opt.zero_grad(); L.backward(); opt.step(); tl += float(L.detach()) * len(idx)
        model.eval()
        sr = sel_regret(D, se, predict(model, D, se)["gain"])
        hist.append(dict(epoch=ep, train_loss=tl / len(tr), select_regret=sr, sec=time.time() - t0))
        print(arm, seed, hist[-1], flush=True)
        if sr < best - 1e-6:
            best, bad = sr, 0; state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state); model.eval()
    return model, best, hist


def run(arm, seed):
    torch.set_num_threads(1)
    D = load_all()
    t0 = time.time()
    model, best, hist = train(arm, seed, D)
    for p in (MODELS, PREDS, OUT):
        p.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELS / f"{arm}_s{seed}.pt")
    ev = np.flatnonzero(np.isin(D["seed"], list(T.SELECT) + list(T.REPORT)))
    out = {"rows": ev}
    modes = ("normal", "shuffle", "parent") if arm != "DP" else ("normal",)
    for mode in modes:
        o = predict(model, D, ev, mode)
        out[f"gain_{mode}"] = o["gain"].numpy(); out[f"comp_{mode}"] = o["comp"].numpy()
        if "rem" in o:
            out[f"rem_{mode}"] = o["rem"].numpy()
    # probe representations: fixed training subsample + report rows
    tr = np.flatnonzero(np.isin(D["seed"], T.TRAIN))
    pf = np.sort(np.random.default_rng(12345).choice(tr, NPROBE, replace=False))
    rp = np.flatnonzero(np.isin(D["seed"], T.REPORT))
    out["probe_fit_rows"] = pf; out["probe_rep_fit"] = predict(model, D, pf)["rep"].numpy().astype(np.float16)
    out["probe_rep_rep"] = predict(model, D, rp)["rep"].numpy().astype(np.float16); out["probe_rep_rows"] = rp
    np.savez_compressed(PREDS / f"{arm}_s{seed}.npz", **out)
    npar = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("aux"))
    json.dump(dict(arm=arm, seed=seed, select_regret=best, history=hist, n_params=npar,
                   n_params_total=sum(p.numel() for p in model.parameters()), train_s=time.time() - t0),
              open(OUT / f"{arm}_s{seed}.json", "w"), indent=1)
    print("DONE", arm, seed, best, f"{time.time() - t0:.0f}s", flush=True)


def _job(a):
    return run(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "all"]); ap.add_argument("--arm"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "train":
        return run(a.arm, a.seed)
    jobs = [(arm, s) for s in range(3) for arm in ("EW", "EWagg", "DP")]
    done = {p.stem for p in OUT.glob("*.json")} if OUT.exists() else set()
    jobs = [j for j in jobs if f"{j[0]}_s{j[1]}" not in done]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_job, jobs):
            pass


if __name__ == "__main__":
    main()
