"""
CPU test 6, Stage 0 (offline, no training): anchor-depth ablation with the
existing Stage B heads (results/latent_corr/anchor_ablation_proposal.md).

Dev trajectories 750051-750060 (full-v3, 1,000 nodes). For anchor depth
d in {0, 2, 3, 4, 6}, every node deeper than d is scored from its depth-d
ancestor (fresh h, z there) by each arm (A direct, E fixed anchor + G, B copy+G,
C pretrained dyn+G, R random dyn+G, D new transition+G; 3 head seeds each).
Recursive arms propagate incrementally over all variable rows along the tree
(numerically identical to candidate replay: verified in the solver, max logit
difference 0.0). Metrics per node: top-1 agreement with fresh v3, centred
logit error vs fresh v3, SB regret where Phase A probed (880 nodes, depth >= 7,
same set for every d). Aggregated per instance, by anchor distance.

python tools/latent_anchor_offline.py --out results/latent_corr/anchor_offline_dev.json
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, json, pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from tools.latent_corr_fit import DEV, PHASE_A
from tools.latent_corr_stageB import (HEADS, NSEEDS, ArmNet, cands, history, inst, load_model_frozen,
                                      random_dynamics, raw_feat, tokens)

DEPTHS = (0, 2, 3, 4, 6)
ARMS = ["A", "E", "B", "C", "R", "D"]
BUCKETS = [(1, 2), (3, 4), (5, 8), (9, 12), (13, 16), (17, 99)]


def bucket(k):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= k <= hi:
            return i


SHALLOW = Path("results/latent_corr/shallow_sb_dev.jsonl")


def _job(seed):
    torch.set_num_threads(1)
    model = load_model_frozen(); policy = model.policy
    dyns = {"C": model.dynamics, "R": random_dynamics(model.dynamics)}
    stats = pickle.load(open(HEADS / "stats.pkl", "rb"))
    mu, sd = torch.as_tensor(stats["mu"]), torch.as_tensor(stats["sd"])
    chosen = json.load(open(HEADS / "chosen.json"))
    d = inst(seed); par, dep = d["par"], d["depth"]; N = len(dep); n_var = d["h"].shape[1]
    nets = {}
    for k in ARMS:
        for s in range(NSEEDS):
            m = ArmNet(k, d["h"].shape[2], len(stats["mu"]), stats, s)
            m.load_state_dict(torch.load(HEADS / f"{k}_{s}_{chosen[k]}.pt")); m.eval(); nets[(k, s)] = m
    sb, pa = {}, {}
    for line in open(PHASE_A):
        r = json.loads(line)
        if r["seed"] == seed:
            for x in r["rows"]:
                if "sb" in x:
                    sb[x["node"]] = x["sb"]; pa[x["node"]] = x
    # join check as in latent_corr_fit: same choice and SB keys within the candidate set
    nid = {int(v): i for i, v in enumerate(d["node"])}
    for node in list(sb):
        i = nid.get(node)
        if i is None or int(d["choice"][i]) != pa[node]["fresh"] or not set(map(int, sb[node])) <= set(cands(d, i).tolist()):
            sb.pop(node); pa.pop(node)
    # shallow probes (depth 1-6), same join check, kept separate from the deep (Phase A) set
    sbS, paS = {}, {}
    if SHALLOW.exists():
        for line in open(SHALLOW):
            r = json.loads(line)
            if r["seed"] != seed:
                continue
            for x in r["rows"]:
                i = nid.get(x["node"])
                if x.get("sb") and i is not None and int(d["choice"][i]) == x["fresh"] and \
                        set(map(int, x["sb"])) <= set(cands(d, i).tolist()):
                    sbS[x["node"]] = x["sb"]; paS[x["node"]] = x
    def regretS(node, ch):
        b = max(sbS[node].values()); x = sbS[node].get(str(ch))
        return None if x is None or b <= 0 else 1 - x / b
    def regret(node, ch):
        b = max(sb[node].values()); x = sb[node].get(str(ch))
        return None if x is None or b <= 0 else 1 - x / b
    order = sorted(range(N), key=lambda n: (dep[n], n))   # parents before children
    nchild = np.zeros(N, int)
    for n in range(N):
        if par[n] >= 0: nchild[par[n]] += 1
    U = np.arange(n_var)
    fresh = {}
    with torch.no_grad():
        for n in range(N):
            F = cands(d, n)
            if len(F):
                fresh[n] = policy(torch.as_tensor(d["h"][n][F].astype(np.float32)),
                                  torch.as_tensor(d["z"][n])[None].expand(len(F), -1)).numpy()
    out = {"seed": seed, "probed": {}, "agg": {}, "shallow": {}}
    out["shallow_ref"] = {"n": len(paS), "by_depth": {
        str(D0): {"n": sum(1 for x in paS.values() if x["depth"] == D0),
                  "fresh": float(np.nanmean([regretS(k, x["fresh"]) if regretS(k, x["fresh"]) is not None else np.nan
                                             for k, x in paS.items() if x["depth"] == D0] or [np.nan])),
                  "pc0": float(np.nanmean([regretS(k, x["pc0"]) if regretS(k, x["pc0"]) is not None else np.nan
                                           for k, x in paS.items() if x["depth"] == D0] or [np.nan]))}
        for D0 in range(1, 7)}}
    out["probed"] = {"fresh": float(np.nanmean([regret(n, pa[n]["fresh"]) if regret(n, pa[n]["fresh"]) is not None else np.nan for n in pa])),
                     "pc0": float(np.nanmean([regret(n, pa[n]["pc0"]) if regret(n, pa[n]["pc0"]) is not None else np.nan for n in pa])),
                     "n": len(pa)}
    for D in DEPTHS:
        anc = np.full(N, -1)
        for n in order:
            if dep[n] == D: anc[n] = n
            elif dep[n] > D and par[n] >= 0: anc[n] = anc[par[n]]
        targets = [n for n in order if dep[n] > D and anc[n] >= 0 and n in fresh and par[n] >= 0]
        for (arm, s), net in nets.items():
            dyn = dyns.get(arm); state, left, tokc = {}, nchild.copy(), {}
            acc = {}   # bucket -> [n, agree, lerr, reg_sum, reg_n]
            accS = {}  # shallow probed nodes by depth -> [n, agree, reg_sum, reg_n]
            with torch.no_grad():
                for n in order:
                    if not (dep[n] > D and anc[n] >= 0 and par[n] >= 0):
                        continue
                    A, p = anc[n], par[n]
                    zA = torch.as_tensor(d["z"][A])[None]
                    F = cands(d, n)
                    f = (torch.as_tensor(raw_feat(d, n, U)) - mu) / sd
                    hA = None
                    if arm in ("A", "E") or p == A:
                        hA = torch.as_tensor(d["h"][A].astype(np.float32))
                    if arm == "A":
                        v = net.direct(torch.cat([hA[F], zA.expand(len(F), -1), f[F]], -1)).squeeze(-1) if len(F) else None
                    else:
                        if arm == "E":
                            h = net.ln(hA + net.G(hA, f))
                        else:
                            if p == A:
                                h0, z0 = hA, zA
                                tk0 = None
                                if dyn is not None:
                                    if A not in tokc: tokc[A] = tokens(dyn, history(d, A))
                                    tk0 = tokc[A]
                            else:
                                h0, z0, tk0 = state[p]
                            a_i = int(d["var"][n])
                            if arm == "B":
                                prior, z1, tk1 = h0, z0, None
                            elif arm in ("C", "R"):
                                a = h0[a_i][None]
                                z1, tk1 = dyn.step(z0, a, tk0, float(d["dir"][n]))
                                prior = dyn.var_dynamics(h0[None], z1, a)[0]
                            else:
                                prior, z1, tk1 = net.T(h0, h0[a_i][None], d["dir"][n]), z0, None
                            h = net.ln(prior + net.G(prior, f))
                            if nchild[n] > 0:
                                state[n] = (h, z1, tk1)
                            if p != A:
                                left[p] -= 1
                                if left[p] == 0: state.pop(p, None)
                        v = policy(h[F], zA.expand(len(F), -1)) if len(F) else None
                    if v is None or n not in fresh:
                        continue
                    v = v.numpy(); u = fresh[n]; ch = int(F[int(np.argmax(v))])
                    b = bucket(int(dep[n] - D)); a_ = acc.setdefault(b, [0, 0.0, 0.0, 0.0, 0])
                    a_[0] += 1; a_[1] += float(ch == int(d["choice"][n]))
                    a_[2] += float(np.mean(((v - v.mean()) - (u - u.mean())) ** 2))
                    node = int(d["node"][n])
                    if node in sbS:
                        rS = regretS(node, ch)
                        sh = accS.setdefault(str(int(dep[n])), [0, 0.0, 0.0, 0])
                        sh[0] += 1; sh[1] += float(ch == int(d["choice"][n]))
                        if rS is not None: sh[2] += rS; sh[3] += 1
                    if node in sb:
                        r = regret(node, ch)
                        if r is not None: a_[3] += r; a_[4] += 1
            out["agg"][f"{D}|{arm}{s}"] = acc
            out["shallow"][f"{D}|{arm}{s}"] = accS
        print(seed, "depth", D, "done", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    res = []
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, DEV):
            res.append(r); print("instance", r["seed"], "complete", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
