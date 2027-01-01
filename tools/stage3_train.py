"""
Stage 3B: train the matched Stage 3A predictors offline and evaluate them
(docs/research/stage3a-plan.md §10.4, §10.5, amendments §11).

    export PYTHONPATH=.
    python tools/stage3_train.py prep                       # -> checkpoints/stage3/dataset.npz
    python tools/stage3_train.py train --arm D --seed 0 [--hp 0.3]
    python tools/stage3_train.py all --workers 4            # every pre-registered run

Split: train 1600-1639, selection 1640-1644 (early stopping, F/G grid),
offline report 1645-1649 (never used for selection).
Outputs: results/stage3/train/<arm>_s<seed>[_hp<hp>].json (selection + report
metrics per instance); models in checkpoints/stage3/models/.
Training is not a timing result (runs in parallel, 1 thread each).
"""
from bnb_wm.threads import limit
limit()
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path("checkpoints/stage3")
DATA = ROOT / "dataset.npz"
OUT = Path("results/stage3/train")
MODELS = ROOT / "models"
TRAIN = range(1600, 1640)
SELECT = range(1640, 1645)
REPORT = range(1645, 1650)
EPS, FLOOR = 1e-3, 1e-6
SHARED = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]
UP, DN = [16, 17], [19, 20, 21]
USE = SHARED + UP + DN                    # 18 structural features (§10.1)
H, HL = 128, 88                           # parameter-matched widths
GRID = (0.1, 0.3, 1.0)                    # lambda (F), beta (G)
LR, BATCH, EPOCHS, PATIENCE = 1e-3, 256, 30, 5


# ----------------------------------------------------------------- data
def prep():
    rows = [json.loads(l) for l in open("results/stage3/collect_manifest.jsonl")]
    rows.sort(key=lambda r: r["seed"])
    keys = dict(X=[], S=[], g=[], comp=[], top=[], seed=[], lnF=[], closed=[], obs=[], crank=[], turn=[])
    for r in rows:
        d = np.load(r["file"])
        assert (d["kid_status"][d["top"] >= 0] == 0).all()
        keys["X"].append(np.nan_to_num(d["X"]).astype(np.float32))
        keys["S"].append(np.nan_to_num(d["S"][..., USE]).astype(np.float32))
        keys["g"].append(np.nan_to_num(d["kid_gcap"]).astype(np.float32))
        c = np.clip(np.nan_to_num(d["comp"]), 0, None)
        keys["comp"].append(np.stack([c[..., 0], c[..., 1], c[..., 2] + c[..., 3]], -1).astype(np.float32))
        keys["top"].append(d["top"])
        keys["seed"].append(np.full(len(d["top"]), r["seed"], np.int32))
        keys["lnF"].append(np.log1p(np.maximum(d["kid_nF"], 0)).astype(np.float32))
        keys["closed"].append(d["kid_closed"].astype(np.float32))
        keys["obs"].append(np.nan_to_num(d["child_obs_top"]).astype(np.float32))
        keys["crank"].append(d["child_rank_of_top"])
        t = d["turnover"]
        keys["turn"].append((t[..., 1] + t[..., 2]).astype(np.float32))
    out = {k: np.concatenate(v) for k, v in keys.items()}
    np.savez(DATA, **out)
    print({k: v.shape for k, v in out.items()})


def load(device="cpu"):
    d = dict(np.load(DATA))
    valid = d["top"] >= 0                                        # (N, 3)
    g = d["g"].astype(np.float64)
    P = np.maximum(g[..., 0], FLOOR) * np.maximum(g[..., 1], FLOOR)
    logP = np.where(valid, np.log(P), -np.inf)
    win = np.argmax(logP, 1)                                     # exact SB3 rule, ties by A-3 rank
    regret_a3 = logP[np.arange(len(win)), win] - logP[:, 0]
    tr = np.isin(d["seed"], TRAIN)
    # normalisation (training instances, valid candidates)
    Xv, Sv = d["X"][tr][valid[tr]], d["S"][tr][valid[tr]]
    mu = np.concatenate([Xv.mean(0), Sv.mean(0)]); sd = np.concatenate([Xv.std(0), Sv.std(0)])
    sd[sd < 1e-6] = 1.0
    inp = (np.concatenate([d["X"], d["S"]], -1) - mu) / sd
    inp[~valid] = 0
    ob = d["obs"][tr][np.broadcast_to(valid[tr][:, None, None, :, None], d["obs"][tr].shape)].reshape(-1, 9)
    omu, osd = ob.mean(0), ob.std(0); osd[osd < 1e-6] = 1.0
    cs = d["comp"][tr][valid[tr]].reshape(-1, 3).std(0)
    # membership classes for parent shortlist k at the child of (t, d): 0 not fractional, 1 child top-3, 2 outside
    cr = d["crank"]
    memb = np.where(cr < 0, 0, np.where(cr < 3, 1, 2))
    mmask = valid[:, :, None, None] & valid[:, None, None, :] & ~np.eye(3, dtype=bool)[:, None, :]
    mmask = np.broadcast_to(mmask, cr.shape)
    w = 1.0 + regret_a3 / (regret_a3[tr].mean() + 1e-3)
    T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
    return dict(
        inp=T(inp), valid=T(valid, torch.bool), g=T(g), lg=T(np.log(g + EPS)), logP=T(logP), win=T(win, torch.long),
        w=T(w), comp=T(d["comp"] / cs), lnF=T(d["lnF"]), closed=T(d["closed"]), obs=T((d["obs"] - omu) / osd),
        memb=T(memb, torch.long), mmask=T(mmask, torch.bool), turn=d["turn"], seed=d["seed"],
        regret_a3=regret_a3, rbar=float(regret_a3[tr].mean()), comp_sd=cs.tolist(),
        comp_sd_t=torch.as_tensor(cs, dtype=torch.float32, device=device))


# ----------------------------------------------------------------- models
NX = 277
NSH = NX + len(SHARED)
NPHI = len(UP) + len(DN)


def phi_of(inp):
    """(B, 3, 295) -> phi (B, 3, 2, 5): the direction's own features, zero-padded."""
    B = inp.shape[0]
    phi = inp.new_zeros(B, 3, 2, NPHI)
    phi[:, :, 0, :len(UP)] = inp[..., NSH:NSH + len(UP)]
    phi[:, :, 1, len(UP):] = inp[..., NSH + len(UP):]
    return phi


class Direct(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(NX + len(USE), H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.head = nn.Linear(H, out)
        self.out = out

    def forward(self, inp, swap=None):
        h = self.body(inp)
        y = self.head(h)
        if self.out == 1:
            return dict(score=y[..., 0], rep=h)
        m, a = y[..., 0], y[..., 1]
        lg = torch.stack([m - a, m + a], -1)                    # log(g + eps): up, down
        return dict(score=2 * m, m=m, a=a, lg=lg, gain=(lg.exp() - EPS).clamp_min(0), rep=h)


class Latent(nn.Module):
    def __init__(self, ncomp=1, succ=False):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(NSH, HL), nn.ReLU())
        self.act = nn.Parameter(torch.randn(2, HL) * 0.1)
        self.T1 = nn.Linear(2 * HL, HL)
        self.Tphi = nn.Linear(NPHI, HL, bias=False)
        self.T2 = nn.Linear(HL, HL)
        self.ln = nn.LayerNorm(HL)
        self.dec = nn.Sequential(nn.Linear(HL, HL), nn.ReLU(), nn.Linear(HL, ncomp))
        self.ncomp = ncomp
        self.succ = nn.Sequential(nn.Linear(HL, HL), nn.ReLU(), nn.Linear(HL, 2 + 27 + 9)) if succ else None

    def forward(self, inp, swap=None):
        s = self.enc(inp[..., :NSH])                             # (B, 3, HL)
        phi = phi_of(inp)
        e = self.act.expand(*s.shape[:2], 2, HL)
        if swap is not None:                                     # arm E: swap both directions' action inputs
            sw = swap[..., None, None]
            phi = torch.where(sw, phi.flip(2), phi)
            e = torch.where(sw, e.flip(2), e)
        S = s[:, :, None, :].expand(-1, -1, 2, -1)
        h = torch.relu(self.T1(torch.cat([S, e], -1)) + self.Tphi(phi))
        s2 = self.ln(S + self.T2(h))                             # (B, 3, 2, HL)
        c = Fn.softplus(self.dec(s2))                            # nonnegative components
        gain = c.sum(-1)
        lg = torch.log(gain + EPS)
        out = dict(score=lg.sum(-1), lg=lg, gain=gain, comp=c, rep=s2)
        if self.succ is not None:
            out["succ"] = self.succ(s2)
        return out


def make(arm):
    if arm.endswith("rel") or arm.endswith("rel2"):   # Stage 3E / final sprint: same model, relative objective
        return make(arm[0])
    return {"B": lambda: Direct(1), "C": lambda: Direct(2), "D": lambda: Latent(), "E": lambda: Latent(),
            "F": lambda: Latent(succ=True), "G": lambda: Latent(ncomp=3)}[arm]()


# ----------------------------------------------------------------- losses / metrics
def huber(p, t, mask):
    l = Fn.smooth_l1_loss(p, t, reduction="none", beta=1.0)
    while mask.dim() < l.dim():
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(l)
    return (l * mask).sum() / mask.sum().clamp_min(1)


def loss_fn(arm, out, D, idx, hp):
    v = D["valid"][idx]
    lg = D["lg"][idx]
    rel2 = arm.endswith("rel2")
    if rel2:
        arm = arm[:-1]
    if arm.endswith("rel"):
        # Stage 3E: within-node centred squared error on L = log(g+ + eps) + log(g- + eps),
        # predicted and target in the same convention (== all-pairs difference loss up to scale)
        vf = v.float()
        e = (out["lg"].sum(-1) - lg.sum(-1)) * vf
        n = vf.sum(1, keepdim=True).clamp_min(1)
        ec = (e - e.sum(1, keepdim=True) / n) * vf
        L = (ec ** 2).sum() / vf.sum().clamp_min(1)
        arm = arm[0]
    else:
        sc = out["score"].masked_fill(~v, -1e9)
        L = (D["w"][idx] * Fn.cross_entropy(sc, D["win"][idx], reduction="none")).mean()
    if arm == "C":
        m, a = lg.mean(-1), (lg[..., 1] - lg[..., 0]) / 2
        L = L + huber(out["m"], m, v) + huber(out["a"], a, v)
    elif arm != "B":
        L = L + huber(out["lg"], lg, v)
    if arm == "G":
        if rel2:   # final sprint S1: outputs in raw gain units; only the residual is s.d.-normalised
            L = L + hp * huber(out["comp"] / D["comp_sd_t"], D["comp"][idx], v)
        else:      # original 3B/3E G: raw outputs compared with s.d.-scaled targets (inconsistent units)
            L = L + hp * huber(out["comp"], D["comp"][idx], v)
    if arm == "F":
        s = out["succ"]
        Ls = huber(s[..., 0], D["lnF"][idx], v) + \
            (Fn.binary_cross_entropy_with_logits(s[..., 1], D["closed"][idx], reduction="none") * v[..., None]).sum() / (2 * v.sum()) + \
            huber(s[..., 2:29].reshape(*s.shape[:3], 3, 9), D["obs"][idx], (v[:, :, None] & v[:, None, :])[:, :, None, :].expand(-1, -1, 2, -1))
        mm = D["mmask"][idx]
        ce = Fn.cross_entropy(s[..., 29:].reshape(-1, 3, 3).reshape(-1, 3), D["memb"][idx].reshape(-1), reduction="none")
        Ls = Ls + (ce * mm.reshape(-1)).sum() / mm.sum().clamp_min(1)
        L = L + hp * Ls
    return L


def choose(arm, out, valid):
    """Exact solver scoring: product of max(g_hat, 1e-6), ties by A-3 rank (first index)."""
    if arm == "B":
        s = out["score"]
    else:
        g = out["gain"].double()
        s = torch.log(g[..., 0].clamp_min(FLOOR)) + torch.log(g[..., 1].clamp_min(FLOOR))
    s = s.masked_fill(~valid, -float("inf"))
    # argmax with lowest index on ties
    mx = s.max(1, keepdim=True).values
    return torch.argmax((s == mx).int() * torch.arange(3, 0, -1, device=s.device), 1)


@torch.no_grad()
def predict(model, D, rows, bs=4096):
    outs = []
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        outs.append(model(D["inp"][r]))
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def regret_of(arm, out, D, rows):
    ch = choose(arm, out, D["valid"][rows])
    lp = D["logP"][rows]
    return (lp[torch.arange(len(rows)), D["win"][rows]] - lp[torch.arange(len(rows)), ch]).numpy(), \
        (ch == D["win"][rows]).numpy()


# ----------------------------------------------------------------- train / evaluate
def train(arm, seed, hp, D):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(arm)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tr = np.flatnonzero(np.isin(D["seed"], TRAIN))
    se = torch.as_tensor(np.flatnonzero(np.isin(D["seed"], SELECT)))
    rng = np.random.default_rng(seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for i in range(0, len(perm), BATCH):
            idx = torch.as_tensor(perm[i:i + BATCH])
            swap = (torch.rand(len(idx), 3) < 0.5) if arm == "E" else None
            out = model(D["inp"][idx], swap=swap)
            L = loss_fn(arm, out, D, idx, hp)
            opt.zero_grad(); L.backward(); opt.step()
            tl += float(L) * len(idx)
        model.eval()
        reg, _ = regret_of(arm, predict(model, D, se), D, se)
        sel = float(np.mean([reg[D["seed"][se.numpy()] == s].mean() for s in SELECT]))
        hist.append(dict(epoch=ep, train_loss=tl / len(tr), select_regret=sel))
        if sel < best - 1e-6:
            best, bad = sel, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best, hist


def report(arm, model, D):
    """Per reporting instance metrics (§10.5 / §11)."""
    rows = torch.as_tensor(np.flatnonzero(np.isin(D["seed"], REPORT)))
    out = predict(model, D, rows)
    reg, agree = regret_of(arm, out, D, rows)
    sd = D["seed"][rows.numpy()]
    v = D["valid"][rows].numpy()
    lg = D["lg"][rows].numpy()
    res = {}
    for s in REPORT:
        k = sd == s
        r = dict(regret=float(reg[k].mean()), agree=float(agree[k].mean()),
                 regret_a3=float(D["regret_a3"][rows.numpy()][k].mean()), n=int(k.sum()))
        if arm != "B":
            p = out["lg"].numpy()[k][v[k]]; t = lg[k][v[k]]           # (n, 2) log(g + eps)
            r["dir_mae"] = float(np.abs(p - t).mean())
            r["swap_mae"] = float(np.abs(p - t[:, ::-1]).mean())
            r["m_mae"] = float(np.abs(p.mean(1) - t.mean(1)).mean())
            r["a_mae"] = float(np.abs((p[:, 1] - p[:, 0]) - (t[:, 1] - t[:, 0])).mean() / 2)
            nt = t[:, 1] != t[:, 0]
            r["dir_acc"] = float(((p[:, 1] > p[:, 0]) == (t[:, 1] > t[:, 0]))[nt].mean())
            r["always_up_acc"] = float((t[:, 0] > t[:, 1])[nt].mean())
        if arm[0] == "G":
            pc = out["comp"].numpy()[k][v[k]]; tc = D["comp"][rows].numpy()[k][v[k]]
            r["comp_mae_scaled"] = np.abs(pc - tc).mean((0, 1)).tolist()
        res[s] = r
    return res


def probe_rep(arm, model, D, rows):
    """[rep*1(up), rep*1(down), onehot d, phi_d] per (parent, candidate, direction); arm None = raw inputs."""
    inp = D["inp"][rows]
    if arm is None:
        rep = inp[:, :, None, :].expand(-1, -1, 2, -1)
    else:
        with torch.no_grad():
            o = predict(model, D, rows)
        rep = o["rep"] if o["rep"].dim() == 4 else o["rep"][:, :, None, :].expand(-1, -1, 2, -1)
    phi = phi_of(inp)
    oh = torch.zeros(*rep.shape[:3], 2); oh[:, :, 0, 0] = 1; oh[:, :, 1, 1] = 1
    up = rep * oh[..., :1]; dn = rep * oh[..., 1:]
    Z = torch.cat([up, dn, oh, phi], -1)
    v = D["valid"][rows][:, :, None].expand(-1, -1, 2)
    return Z[v].numpy().astype(np.float64), D["turn"][rows.numpy()][v.numpy()], \
        np.broadcast_to(D["seed"][rows.numpy()][:, None, None], v.shape)[v.numpy()]


def turnover_probe(arm, model, D, alpha=1.0, n_fit=20000):
    # identical probe budget for every arm: the same fixed subsample of training parents
    tr = np.flatnonzero(np.isin(D["seed"], TRAIN))
    tr = torch.as_tensor(np.sort(np.random.default_rng(12345).choice(tr, n_fit, replace=False)))
    te = torch.as_tensor(np.flatnonzero(np.isin(D["seed"], REPORT)))
    Ztr, ytr, _ = probe_rep(arm, model, D, tr)
    Zte, yte, ste = probe_rep(arm, model, D, te)
    mu, sd = Ztr.mean(0), Ztr.std(0); sd[sd < 1e-8] = 1.0
    Ztr = np.c_[(Ztr - mu) / sd, np.ones(len(Ztr))]; Zte = np.c_[(Zte - mu) / sd, np.ones(len(Zte))]
    Rg = alpha * np.eye(Ztr.shape[1]); Rg[-1, -1] = 0
    beta = np.linalg.solve(Ztr.T @ Ztr + Rg, Ztr.T @ ytr)
    e = np.abs(Zte @ beta - yte)
    return {int(s): float(e[ste == s].mean()) for s in REPORT}


def run(arm, seed, hp):
    torch.set_num_threads(1)
    D = load()
    t0 = time.time()
    model, sel, hist = train(arm, seed, hp, D)
    MODELS.mkdir(parents=True, exist_ok=True)
    tag = f"{arm}_s{seed}" + (f"_hp{hp}" if arm in "FG" else "")
    torch.save(model.state_dict(), MODELS / f"{tag}.pt")
    out = dict(arm=arm, seed=seed, hp=hp if arm in "FG" else None, select_regret=sel, history=hist,
               n_params=sum(p.numel() for n, p in model.named_parameters() if not n.startswith("succ")),
               report=report(arm, model, D), turnover_mae=turnover_probe(arm, model, D),
               rbar_train=D["rbar"], comp_sd=D["comp_sd"], train_s=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"{tag}.json", "w"), indent=1)
    print(tag, f"select={sel:.4f}", f"report={np.mean([r['regret'] for r in out['report'].values()]):.4f}",
          f"turn={np.mean(list(out['turnover_mae'].values())):.3f}", f"{out['train_s']:.0f}s", flush=True)
    return tag


def inputs_probe():
    torch.set_num_threads(4)
    D = load()
    out = dict(turnover_mae=turnover_probe(None, None, D))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "inputs_probe.json", "w"), indent=1)
    print("inputs-only probe", out)


def _job(a):
    return run(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "all", "probe_inputs", "rel", "rel2"])
    ap.add_argument("--arm"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hp", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "prep":
        return prep()
    if a.cmd == "train":
        return run(a.arm, a.seed, a.hp)
    if a.cmd == "probe_inputs":
        return inputs_probe()
    if a.cmd in ("rel", "rel2"):                    # Stage 3E Step 1 (G-rel keeps beta = 0.3); S1: G-rel2
        jobs = ([("Crel", s, 0.0) for s in range(3)] + [("Grel", s, 0.3) for s in range(3)]) if a.cmd == "rel" \
            else [("Grel2", s, 0.3) for s in range(3)]
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            for t in pool.imap_unordered(_job, jobs):
                pass
        return
    jobs = [(arm, s, 0.0) for arm in "BCDE" for s in range(3)] + \
           [(arm, s, hp) for arm in "FG" for hp in GRID for s in range(3)]
    done = {p.stem for p in OUT.glob("*.json")} if OUT.exists() else set()
    jobs = [j for j in jobs if (f"{j[0]}_s{j[1]}" + (f"_hp{j[2]}" if j[0] in "FG" else "")) not in done]
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for t in pool.imap_unordered(_job, jobs):
            pass


if __name__ == "__main__":
    main()
