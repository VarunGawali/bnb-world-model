"""
Exploratory (not a gate): does learned dynamics help when the anchor is stale?
Stage B heads (all 3 seeds) on the dev trajectories.

  1. Matched targets: every deep node with an ancestor at distance 16, scored at
     k = 8, 10, 12, 14, 16 from the ancestor at that distance (same targets at
     every k).
  2. Staleness strata: every deep node at k = 8 (seed 0..2), with
       D_LP   = ||x_t - x_A||_1 / (||x_A||_1 + 1e-9)     (LP solution change)
       J      = Jaccard distance between fractional sets of t and A
       Dint   = number of variables whose rounded LP value changed since A
Teacher-relative metrics on all targets (top-1 agreement, Spearman, centred
logit error); SB regret where Phase A probed the node.

python tools/latent_corr_horizon.py --out results/latent_corr/horizon_dev.json
"""
import argparse, json, pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from tools.latent_corr_fit import DEV, PHASE_A
from tools.latent_corr_stageB import (ARMS, HEADS, NSEEDS, ArmNet, cands, history, inst,
                                      load_model_frozen, random_dynamics, raw_feat, tokens)

HKS = (8, 10, 12, 14, 16)


def _job(seed):
    torch.set_num_threads(1)
    model = load_model_frozen(); policy = model.policy
    dyns = {"C": model.dynamics, "R": random_dynamics(model.dynamics)}
    stats = pickle.load(open(HEADS / "stats.pkl", "rb"))
    mu, sd = torch.as_tensor(stats["mu"]), torch.as_tensor(stats["sd"])
    chosen = json.load(open(HEADS / "chosen.json"))
    d = inst(seed); par = d["par"]; H = d["h"].shape[2]
    nets = {}
    for k in ARMS:
        for s in range(NSEEDS):
            n_ = ArmNet(k, H, len(stats["mu"]), stats, s)
            n_.load_state_dict(torch.load(HEADS / f"{k}_{s}_{chosen[k]}.pt")); n_.eval(); nets[(k, s)] = n_
    sb = {}
    for line in open(PHASE_A):
        r = json.loads(line)
        if r["seed"] == seed:
            sb = {x["node"]: x["sb"] for x in r["rows"] if "sb" in x}
    tokc = {}
    rows = []
    with torch.no_grad():
        for n in range(len(d["node"])):
            if d["depth"][n] < 7 or par[n] < 0:
                continue
            chain = [n]
            while par[chain[0]] >= 0 and len(chain) <= 16:
                chain.insert(0, par[chain[0]])
            dist = len(chain) - 1
            ks = [8] if dist >= 8 else []
            matched = dist >= 16
            if matched:
                ks = list(HKS)
            if not ks:
                continue
            F = cands(d, n)
            u = policy(torch.as_tensor(d["h"][n][F].astype(np.float32)),
                       torch.as_tensor(d["z"][n])[None].expand(len(F), -1)).numpy()
            choice, node = int(d["choice"][n]), int(d["node"][n])
            for k in ks:
                path = chain[len(chain) - 1 - k:]
                A, steps = path[0], path[1:]
                xA, xT = d["xv"][A][:, 13], d["xv"][n][:, 13]
                FA = set(cands(d, A).tolist()); FT = set(F.tolist())
                stale = dict(dlp=float(np.abs(xT - xA).sum() / (np.abs(xA).sum() + 1e-9)),
                             jac=float(1 - len(FA & FT) / max(len(FA | FT), 1)),
                             dint=int((np.round(xT) != np.round(xA)).sum()))
                acts = np.array([int(d["var"][j]) for j in steps])
                U = np.unique(np.concatenate([F, acts])); pos = {int(v): i for i, v in enumerate(U)}
                fi = torch.as_tensor([pos[int(v)] for v in F]); act = np.array([pos[int(v)] for v in acts])
                dirs = np.array([float(d["dir"][j]) for j in steps], dtype=np.float32)
                feats = [(torch.as_tensor(raw_feat(d, j, U)) - mu) / sd for j in steps]
                hA = torch.as_tensor(d["h"][A][U].astype(np.float32)); zA = torch.as_tensor(d["z"][A])[None]
                res = {}
                for (arm, s), net in nets.items():
                    dyn = dyns.get(arm)
                    tok = None
                    if dyn is not None:
                        if (arm, A) not in tokc:
                            tokc[(arm, A)] = tokens(dyn, history(d, A))
                        tok = tokc[(arm, A)]
                    sc, _, _ = net.rollout(hA, zA, tok, feats, act, dirs, dyn, policy, [fi] * len(steps))
                    v = sc[-1].numpy(); ch = int(F[int(np.argmax(v))])
                    ra, rb = np.argsort(np.argsort(v)), np.argsort(np.argsort(u))
                    reg = None
                    if node in sb:
                        b = max(sb[node].values()); x = sb[node].get(str(ch))
                        reg = None if x is None or b <= 0 else 1 - x / b
                    res[f"{arm}{s}"] = [int(ch == choice), float(np.corrcoef(ra, rb)[0, 1]) if len(v) > 2 else None,
                                        float(np.mean(((v - v.mean()) - (u - u.mean())) ** 2)), reg]
                rows.append(dict(node=node, k=k, matched=matched, nF=len(F), **stale, r=res))
    return dict(seed=seed, rows=rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = []
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, DEV):
            out.append(r); print(r["seed"], len(r["rows"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
