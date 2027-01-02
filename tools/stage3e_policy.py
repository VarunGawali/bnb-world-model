"""
Stage 3E Step 2 deployed policies (docs/research/stage3a-plan.md §20): frozen
C-rel / G-rel checkpoints + frozen threshold τ, evaluated in numpy inside the
A-3 solver at deep nodes (depth > 3, >= 2 fractional) over A-3's top-3.

Inputs per candidate (as in training): A-3's own 277 deep-scorer inputs (taken
from A-3's call at this node, exact) + the 18 structural features
(bnb_wm.struct_features, HiGHS row activity), z-scored with the training stats.
Decision: L = log max(g+,1e-6) + log max(g-,1e-6) on predicted gains;
challenger j = argmax_{j != A-3} L_j (ties: A-3 rank); override iff
L_j - L_A-3 >= τ. Otherwise A-3's choice.

    python tools/stage3e_policy.py freeze      # writes the frozen policy files (before fresh instances)
"""
import json
import time
from pathlib import Path

import numpy as np

FROZEN = Path("results/stage3/stage3e_frozen_policy.json")
NORM = Path("checkpoints/stage3/models/stage3e_norm.npz")
FLOOR, EPS = 1e-6, 1e-3
_CACHE = {}


def freeze():
    """Pre-specified rule (§20): per arm, the seed with the best selection-set thresholded net; its τ."""
    import torch
    import tools.stage3_train as T
    st = json.load(open("results/stage3/stage3e_step1.json"))
    out = {}
    for name, arm in (("C-rel", "Crel"), ("G-rel", "Grel")):
        cfgs = st["configs"][name]
        k = int(np.argmax([c["sel_net"] for c in cfgs]))
        out[name] = dict(arm=arm, seed=k, ckpt=str(T.MODELS / f"{arm}_s{k}.pt"), tau=cfgs[k]["tau"], sel_net=cfgs[k]["sel_net"])
    # training normalisation (as tools/stage3_train.load)
    d = dict(np.load(T.DATA))
    valid = d["top"] >= 0
    tr = np.isin(d["seed"], T.TRAIN)
    Xv, Sv = d["X"][tr][valid[tr]], d["S"][tr][valid[tr]]
    mu = np.concatenate([Xv.mean(0), Sv.mean(0)]); sd = np.concatenate([Xv.std(0), Sv.std(0)]); sd[sd < 1e-6] = 1.0
    np.savez(NORM, mu=mu.astype(np.float64), sd=sd.astype(np.float64))
    out["norm"] = str(NORM)
    out["use"] = T.USE
    FROZEN.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _np_weights(arm, ckpt):
    import torch
    sd = {k: v.numpy().astype(np.float64) for k, v in torch.load(ckpt, map_location="cpu").items()}
    if arm == "Crel":
        return dict(kind="C", W1=sd["body.0.weight"], b1=sd["body.0.bias"], W2=sd["body.2.weight"], b2=sd["body.2.bias"],
                    W3=sd["head.weight"], b3=sd["head.bias"])
    HL = sd["act"].shape[1]
    T1 = sd["T1.weight"]
    return dict(kind="G", We=sd["enc.0.weight"], be=sd["enc.0.bias"], T1s=T1[:, :HL],
                dirbias=sd["act"] @ T1[:, HL:].T + sd["T1.bias"], Tphi=sd["Tphi.weight"], W2=sd["T2.weight"], b2=sd["T2.bias"],
                lnw=sd["ln.weight"], lnb=sd["ln.bias"], D1=sd["dec.0.weight"], d1=sd["dec.0.bias"], D2=sd["dec.2.weight"], d2=sd["dec.2.bias"])


def load(name):
    if name not in _CACHE:
        fz = json.load(open(FROZEN))[name]
        nz = np.load(NORM)
        _CACHE[name] = dict(W=_np_weights(fz["arm"], fz["ckpt"]), tau=float(fz["tau"]), mu=nz["mu"], sd=nz["sd"],
                            use=json.load(open(FROZEN))["use"])
    return _CACHE[name]


NX, NSH = 277, 277 + 13


def gains(P, x):
    """x: (k, 295) normalised inputs -> predicted gains (k, 2) [up, down]."""
    W = P["W"]
    r = lambda z: np.maximum(z, 0.0)
    if W["kind"] == "C":
        y = r(r(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
        m, a = y[:, 0], y[:, 1]
        return np.maximum(np.exp(np.stack([m - a, m + a], 1)) - EPS, 0.0)
    k = len(x)
    s = r(x[:, :NSH] @ W["We"].T + W["be"])
    phi = np.zeros((k, 2, 5))
    phi[:, 0, :2] = x[:, NSH:NSH + 2]
    phi[:, 1, 2:] = x[:, NSH + 2:]
    h = r((s @ W["T1s"].T)[:, None, :] + phi @ W["Tphi"].T + W["dirbias"][None])
    u = s[:, None, :] + h @ W["W2"].T + W["b2"]
    mu, var = u.mean(-1, keepdims=True), u.var(-1, keepdims=True)
    s2 = (u - mu) / np.sqrt(var + 1e-5) * W["lnw"] + W["lnb"]
    c = np.logaddexp(0.0, r(s2 @ W["D1"].T + W["d1"]) @ W["D2"].T + W["d2"])
    return c.sum(-1)


def decide(P, X, S24, a3_index=0):
    """X: (k, 277) A-3 inputs, S24: (k, 24) structural features, rows in A-3 order. Returns row index."""
    x = (np.concatenate([X, S24[:, P["use"]]], 1) - P["mu"]) / P["sd"]
    g = gains(P, x)
    L = np.log(np.maximum(g[:, 0], FLOOR)) + np.log(np.maximum(g[:, 1], FLOOR))
    j = 1 + int(np.argmax(L[1:]))                     # first max = best A-3 rank among challengers
    return (j if L[j] - L[0] >= P["tau"] else 0), float(L[j] - L[0])


def rerank(self, node, lp, frac_idx, default_var, name, hold):
    """Called from latent_prop_solver's S._shallow_rerank for shallow_rerank = 's3e_<C|G>'."""
    from bnb_wm.struct_features import StructCache
    t0 = time.perf_counter()
    P = load(name)
    F = np.asarray(frac_idx, dtype=np.int64)
    lg = self._last_policy_scores[F].numpy()
    order = np.argsort(-lg, kind="stable")[:3]
    top = F[order]
    assert int(top[0]) == int(default_var)
    d = self._diag
    if getattr(self, "_s3e_cache", None) is None:          # one-off per instance, reported separately
        tc = time.perf_counter()
        self._s3e_cache = StructCache(self._A, self._b)
        d["s3e_cache_time"] = time.perf_counter() - tc
    sol = lp.sol
    S = self._s3e_cache.features(sol["x"], sol["y"], sol["rc"], top, row_act=sol["slack"])
    X = hold["X"][order]
    i, adv = decide(P, X, S)
    d["rerank_nodes"] = d.get("rerank_nodes", 0) + 1
    d["rerank_changed"] = d.get("rerank_changed", 0) + int(i != 0)
    d["rerank_time"] = d.get("rerank_time", 0.0) + time.perf_counter() - t0
    return int(top[i])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["freeze"]:
        freeze()
