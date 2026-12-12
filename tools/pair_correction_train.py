"""
pair_correction_train.py — residual child-pair scorer at scale (Codex report
2026-12-12, fix #1) on the HiGHS training trajectories.

stats   : describe the stored strong-branching scores (convention unknown:
          collect_highs.py is missing) — ranges, ties, floors, negatives.
extract : with the frozen joint-v2 model, for up to --per_file nodes of each
          trajectory: shortlist = top-5 candidates by policy logit; per
          candidate the imagined child-pair features
          [u- + u+, |u- - u+|], u^d = [z'-z, h'_i-h_i, r_hat, b_hat-b_parent],
          the parent features [z, h_i], the policy logit and the stored SB
          score. File split = scripts/train_highs.py (seed 42, 80/10/10), so
          the test files were never seen by Phase 4.
train   : s_i = policy_i + f(x_i), f linear or MLP (last layer zero-init),
          within-node listwise CE against q = max(SB,eps)/sum, early stopping
          on validation CE; feature sets pair / parent / shuffled (pair
          features permuted among the node's candidates). Test metrics:
          within-node Spearman with SB, SB top-1 agreement, SB loss
          1 - SB(pick)/max SB, share of policy picks changed, paired
          differences vs policy with a file-clustered bootstrap CI.

    PYTHONPATH=. python tools/pair_correction_train.py stats   --data_dir D...
    PYTHONPATH=. python tools/pair_correction_train.py extract --data_dir D... --out F.npz
    PYTHONPATH=. python tools/pair_correction_train.py train   --feats F.npz --out_dir R
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

CKPT = "checkpoints/retrain_v2/joint/phase4_best.pt"
K = 5
EPS = 1e-6


def list_files(dirs):
    files = sorted(f for d in dirs for f in Path(d).glob("**/*.npz") if not f.name.endswith("_cut.npz"))
    rng = random.Random(42)                       # same split as scripts/train_highs.py
    rng.shuffle(files)
    n = len(files)
    return {"train": files[:int(0.8 * n)], "val": files[int(0.8 * n):int(0.9 * n)],
            "test": files[int(0.9 * n):]}


def stats(a):
    files = sum(list_files(a.data_dir).values(), [])
    rng = random.Random(0)
    rng.shuffle(files)
    vals, per_node = [], {"n": 0, "nonfinite": 0, "all_equal": 0, "has_neg": 0,
                          "max_le_eps": 0, "top_tie": 0}
    for f in files[:a.max_files]:
        with np.load(f, allow_pickle=True) as d:
            if "sb_scores" not in d.files:
                continue
            for s in d["sb_scores"]:
                s = np.asarray(s, np.float64)
                if s.size < 2:
                    continue
                per_node["n"] += 1
                if not np.isfinite(s).all():
                    per_node["nonfinite"] += 1
                    s = s[np.isfinite(s)]
                    if s.size < 2:
                        continue
                per_node["all_equal"] += int(np.ptp(s) == 0)
                per_node["has_neg"] += int((s < 0).any())
                per_node["max_le_eps"] += int(s.max() <= 1e-6)
                per_node["top_tie"] += int((s == s.max()).sum() > 1)
                vals.append(s)
    allv = np.concatenate(vals)
    q = np.quantile(allv, [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
    ratio = np.array([v.max() / max(np.median(v), 1e-12) for v in vals if v.max() > 0])
    out = {"nodes": per_node, "values": int(allv.size), "quantiles": q.tolist(),
           "share_le_1e-6": float((allv <= 1e-6).mean()), "share_exact_1e-6": float(np.isclose(allv, 1e-6).mean()),
           "share_zero": float((allv == 0).mean()), "share_negative": float((allv < 0).mean()),
           "max_over_median_q": np.quantile(ratio, [0.1, 0.5, 0.9]).tolist()}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


@torch.no_grad()
def extract(a):
    from torch_geometric.data import Batch
    from bnb_wm.data.datasets import build_pyg_data
    from bnb_wm.model.world_model import BnBWorldModel
    from bnb_wm.training.checkpoint import load_weights_only
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = BnBWorldModel().to(dev)
    load_weights_only(m, CKPT, device=dev)
    m.eval()
    split = list_files(a.data_dir)
    rng = np.random.default_rng(0)
    rec = {k: [] for k in ("pair", "parent", "policy", "sb", "file", "split", "tier")}
    dirs = torch.tensor([-1.0, 1.0], device=dev).repeat(K)          # [down, up] per candidate
    t0, n_files = time.time(), 0
    for sp, files in split.items():
        cap = a.max_files_per_split
        for fi, f in enumerate(files[:cap] if cap else files):
            try:
                d = dict(np.load(f, allow_pickle=True))
            except Exception as e:                                  # unreadable file: skip, count
                print(f"skip {f}: {e}")
                continue
            if "sb_scores" not in d:
                continue
            T = int(d["n_steps"])
            steps = rng.permutation(T)[:a.per_file]
            for t in steps:
                aset = np.asarray(d["action_sets"][t], np.int64)
                sb = np.asarray(d["sb_scores"][t], np.float64)
                if aset.size < K or sb.size != aset.size or not np.isfinite(sb).all():
                    continue
                g = build_pyg_data(d["var_features"][t], d["con_features"][t],
                                   d["edge_indices"][t], d["edge_values"][t])
                b = Batch.from_data_list([g]).to(dev)
                h, z = m.encode(b)
                pol = m.policy_scores(h, z, torch.zeros(h.size(0), dtype=torch.long, device=dev))
                local = torch.as_tensor(aset, device=dev)
                top = torch.topk(pol[local], K).indices
                cands = local[top]
                sbk = sb[top.cpu().numpy()]
                if np.ptp(sbk) == 0:
                    continue
                zf, hf, _ = m.dynamics_step_full_batched(
                    z.expand(2 * K, -1), h[cands].repeat_interleave(2, 0),
                    h.unsqueeze(0).expand(2 * K, -1, -1), None, dirs)
                base = m.dynamics_bound_pred(z).reshape(-1)[0]
                idx = cands.repeat_interleave(2)
                dh = hf[torch.arange(2 * K, device=dev), idx] - h[idx]
                u = torch.cat([zf - z, dh, m.dynamics_reward_pred(zf).reshape(-1, 1),
                               (m.dynamics_bound_pred(zf).reshape(-1) - base).reshape(-1, 1)], 1)
                u = u.view(K, 2, -1)
                pair = torch.cat([u[:, 0] + u[:, 1], (u[:, 0] - u[:, 1]).abs()], 1)
                parent = torch.cat([z.expand(K, -1), h[cands]], 1)
                rec["pair"].append(pair.half().cpu().numpy())
                rec["parent"].append(parent.half().cpu().numpy())
                rec["policy"].append(pol[cands].float().cpu().numpy())
                rec["sb"].append(sbk.astype(np.float64))
                rec["file"].append(str(f))
                rec["split"].append(sp)
                rec["tier"].append(Path(f).parent.name)
            n_files += 1
            if n_files % 200 == 0:
                print(f"{n_files} files, {len(rec['sb'])} nodes, {time.time() - t0:.0f}s", flush=True)
    np.savez(a.out, pair=np.stack(rec["pair"]), parent=np.stack(rec["parent"]),
             policy=np.stack(rec["policy"]), sb=np.stack(rec["sb"]), files=np.array(rec["file"]),
             split=np.array(rec["split"]), tier=np.array(rec["tier"]))
    print(f"saved {len(rec['sb'])} nodes to {a.out} ({time.time() - t0:.0f}s)")


def _rank(x):
    from scipy.stats import rankdata
    return np.stack([rankdata(r) for r in x])


def metrics(S, P, SB):
    pick, ppick = S.argmax(1), P.argmax(1)
    n = np.arange(len(S))
    rs, rb = _rank(S), _rank(SB)
    ok = (np.ptp(S, 1) > 0) & (np.ptp(SB, 1) > 0)
    rho = np.full(len(S), np.nan)
    rs_c, rb_c = rs[ok] - rs[ok].mean(1, keepdims=True), rb[ok] - rb[ok].mean(1, keepdims=True)
    rho[ok] = (rs_c * rb_c).sum(1) / np.sqrt((rs_c ** 2).sum(1) * (rb_c ** 2).sum(1))
    B = np.maximum(SB, EPS)
    return {"rho": rho, "top1": (pick == SB.argmax(1)).astype(float),
            "loss": 1 - B[n, pick] / B.max(1), "changed": (pick != ppick).astype(float)}


def train(a):
    import torch.nn as nn
    D = np.load(a.feats, allow_pickle=True)
    split, files = D["split"], D["files"]
    P = D["policy"].astype(np.float32)
    SB = D["sb"]
    B = np.maximum(SB, EPS)
    Q = (B / B.sum(1, keepdims=True)).astype(np.float32)
    rng = np.random.default_rng(0)
    feats = {"pair": D["pair"].astype(np.float32), "parent": D["parent"].astype(np.float32)}
    perm = np.stack([rng.permutation(K) for _ in range(len(P))])
    feats["shuffled"] = np.take_along_axis(feats["pair"], perm[:, :, None], 1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = split == "train", split == "val", split == "test"
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = metrics(P[te], P[te], SB[te])
    res = {"nodes": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
           "tiers_test": {t: int((D["tier"][te] == t).sum()) for t in np.unique(D["tier"])},
           "policy": {k: float(np.nanmean(v)) for k, v in base.items()}, "runs": {}}
    tf = files[te]
    uf = np.unique(tf)
    fidx = np.searchsorted(uf, tf)
    lines = [f"nodes train/val/test {tr.sum()}/{va.sum()}/{te.sum()}; test policy: "
             f"rho_sb {res['policy']['rho']:+.3f} top1 {res['policy']['top1']:.3f} "
             f"SB-loss {res['policy']['loss']:.3f}",
             f"{'run':18s} {'rho_sb':>7s} {'d rho [95% CI]':>24s} {'top1':>6s} {'SB-loss':>8s} "
             f"{'d loss [95% CI]':>24s} {'changed':>8s}"]

    def ci(diff):
        per_f = np.bincount(fidx, weights=np.nan_to_num(diff), minlength=len(uf))
        cnt = np.bincount(fidx, weights=~np.isnan(diff), minlength=len(uf))
        bs = []
        for _ in range(2000):
            s = rng.integers(0, len(uf), len(uf))
            bs.append(per_f[s].sum() / max(cnt[s].sum(), 1))
        return np.percentile(bs, [2.5, 97.5])

    for name, X in feats.items():
        mu = X[tr].reshape(-1, X.shape[2]).mean(0)
        sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-6
        Xs = torch.tensor((X - mu) / sd, device=dev)
        Pt, Qt = torch.tensor(P, device=dev), torch.tensor(Q, device=dev)
        for kind in ("linear", "mlp"):
            torch.manual_seed(0)
            if kind == "linear":
                f = nn.Linear(X.shape[2], 1)
                wd = 1e-3
            else:
                f = nn.Sequential(nn.Linear(X.shape[2], 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
                wd = 1e-4
            last = f if kind == "linear" else f[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            f = f.to(dev)
            opt = torch.optim.AdamW(f.parameters(), lr=1e-3, weight_decay=wd)

            def ce(mask):
                s = Pt[mask] + f(Xs[mask]).squeeze(-1)
                return -(Qt[mask] * torch.log_softmax(s, 1)).sum(1).mean()

            idx_tr = np.flatnonzero(tr)
            best, best_state, bad = float("inf"), None, 0
            for ep in range(a.epochs):
                f.train()
                rng.shuffle(idx_tr)
                for i in range(0, len(idx_tr), 512):
                    mb = torch.as_tensor(idx_tr[i:i + 512], device=dev)
                    opt.zero_grad()
                    loss = ce(mb)
                    loss.backward()
                    opt.step()
                f.eval()
                with torch.no_grad():
                    v = float(ce(torch.as_tensor(np.flatnonzero(va), device=dev)))
                if v < best - 1e-5:
                    best, bad = v, 0
                    best_state = {k: t.clone() for k, t in f.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 8:
                        break
            f.load_state_dict(best_state)
            f.eval()
            with torch.no_grad():
                S = (Pt + f(Xs).squeeze(-1)).cpu().numpy()
            mt = metrics(S[te], P[te], SB[te])
            dr, dl = mt["rho"] - base["rho"], mt["loss"] - base["loss"]
            r = {k: float(np.nanmean(v)) for k, v in mt.items()}
            r.update(d_rho=float(np.nanmean(dr)), d_rho_ci=ci(dr).tolist(),
                     d_loss=float(np.nanmean(dl)), d_loss_ci=ci(dl).tolist(),
                     val_ce=best, epochs=ep + 1)
            for tier in np.unique(D["tier"][te]):
                tm = D["tier"][te] == tier
                r[f"d_rho_{tier}"] = float(np.nanmean(dr[tm]))
                r[f"d_loss_{tier}"] = float(np.nanmean(dl[tm]))
            res["runs"][f"{name}_{kind}"] = r
            torch.save({"state": f.state_dict(), "mu": mu, "sd": sd, "kind": kind, "features": name},
                       out_dir / f"head_{name}_{kind}.pt")
            lines.append(f"{name + '_' + kind:18s} {r['rho']:+7.3f} {r['d_rho']:+7.3f} "
                         f"[{r['d_rho_ci'][0]:+.3f}, {r['d_rho_ci'][1]:+.3f}] {r['top1']:6.3f} "
                         f"{r['loss']:8.3f} {r['d_loss']:+7.3f} [{r['d_loss_ci'][0]:+.3f}, "
                         f"{r['d_loss_ci'][1]:+.3f}] {r['changed']:8.1%}")
            print(lines[-1], flush=True)
    s = "\n".join(lines)
    (out_dir / "summary.md").write_text(f"```\n{s}\n```\n")
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1))
    print(s)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stats")
    s.add_argument("--data_dir", nargs="+", required=True)
    s.add_argument("--max_files", type=int, default=400)
    s.add_argument("--out")
    e = sp.add_parser("extract")
    e.add_argument("--data_dir", nargs="+", required=True)
    e.add_argument("--per_file", type=int, default=16)
    e.add_argument("--max_files_per_split", type=int, default=0)
    e.add_argument("--out", required=True)
    t = sp.add_parser("train")
    t.add_argument("--feats", required=True)
    t.add_argument("--out_dir", required=True)
    t.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()
    {"stats": stats, "extract": extract, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
