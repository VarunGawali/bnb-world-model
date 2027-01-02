"""
DP solver confirmation (docs/research/dp-confirmation.md): frozen Stage 5 DP (direct
pooled predictor with LP-entity / replacement-pressure features) + frozen threshold τ,
evaluated in numpy inside the A-3 solver at deep nodes over A-3's top-3.

    python tools/dp_policy.py freeze     # writes the frozen policy + normalisation (before fresh instances)
"""
import json
import time
from pathlib import Path

import numpy as np

FROZEN = Path("results/stage5/dp_frozen_policy.json")
NORM = Path("checkpoints/stage5/dp_norm.npz")
FLOOR, EPS, EPS_Q, K_COL = 1e-6, 1e-3, 0.01, 48
_C = {}


def freeze():
    import tools.stage3_train as T
    import tools.stage5_train as S5
    r = json.load(open("results/stage5/offline_results.json"))["DP"]
    k = int(np.argmax([o["normal"]["sel_net"] for o in r]))
    # stage-5 entity normalisation, exactly as tools/stage5_train.load_all (training instances)
    D = T.load()
    seeds = sorted(set(D["seed"].tolist()))
    parts = {q: [] for q in ("rows_base", "rows_mask", "rows_cand", "cols")}
    for s in seeds:
        f = np.load(S5.FEAT / f"feat_{s}.npz")
        for q in parts:
            parts[q].append(f[q])
    E = {q: np.concatenate(v) for q, v in parts.items()}
    tr = np.isin(D["seed"], T.TRAIN)
    rb, rc, co = E["rows_base"].astype(np.float32), E["rows_cand"].astype(np.float32), E["cols"].astype(np.float32)
    rb[..., 1] = np.log1p(np.maximum(rb[..., 1], 0)); rc[..., 1] = np.log1p(np.maximum(rc[..., 1], 0))
    co[..., 2] = np.log1p(np.maximum(co[..., 2], 0)); co[..., 3] = np.log1p(np.maximum(co[..., 3], 0))
    m = E["rows_mask"][tr]
    rbm, rbs = rb[tr][m].mean(0), rb[tr][m].std(0) + 1e-6
    rcv = rc[tr][np.broadcast_to(m[:, None, :], rc[tr].shape[:3])]
    rcm, rcs = rcv.mean(0), rcv.std(0) + 1e-6
    com, cos_ = co[tr].reshape(-1, 6).mean(0), co[tr].reshape(-1, 6).std(0) + 1e-6
    nz = np.load("checkpoints/stage3/models/stage3e_norm.npz")             # [X, S18] normalisation (Stage 3 training stats)
    np.savez(NORM, rbm=rbm, rbs=rbs, rcm=rcm, rcs=rcs, com=com, cos=cos_, mu=nz["mu"], sd=nz["sd"])
    out = dict(seed=k, ckpt=str(S5.MODELS / f"DP_s{k}.pt"), tau=r[k]["normal"]["tau"], sel_net=r[k]["normal"]["sel_net"],
               norm=str(NORM), use=T.USE)
    FROZEN.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def load():
    if "P" not in _C:
        import torch
        fz = json.load(open(FROZEN))
        sd = {k: v.numpy().astype(np.float64) for k, v in torch.load(fz["ckpt"], map_location="cpu").items()}
        nz = dict(np.load(fz["norm"]))
        _C["P"] = dict(sd=sd, nz=nz, tau=float(fz["tau"]), use=fz["use"])
    return _C["P"]


def gains(P, inp, rows_f, rmask, y, inc, cols_f, absr):
    """numpy forward of tools/stage5_train.DP. inp (k,295); rows_f (k,P,7); cols_f (k,48,7). Returns gains (k,2) [up,down]."""
    W = P["sd"]
    relu = lambda z: np.maximum(z, 0.0)
    hr = relu(rows_f @ W["rt.0.weight"].T + W["rt.0.bias"]) * rmask[..., None]
    n = np.maximum(rmask.sum(-1, keepdims=True), 1)
    pr = np.concatenate([(hr * y[..., None]).sum(1), hr.sum(1) / n, (hr * inc[..., None]).sum(1)], -1)
    hc = relu(cols_f @ W["ct.0.weight"].T + W["ct.0.bias"])
    pc = np.concatenate([(hc * absr[..., None]).sum(1), hc.mean(1)], -1)
    return _head(P, np.concatenate([inp, pr, pc], -1))


def _head(P, features, audit=None):
    W = P["sd"]
    relu = lambda z: np.maximum(z, 0.0)
    h = relu(features @ W["body.0.weight"].T + W["body.0.bias"])
    h = relu(h @ W["body.2.weight"].T + W["body.2.bias"])
    o = h @ W["head.weight"].T + W["head.bias"]
    m, a = o[:, 0], o[:, 1]
    g = np.maximum(np.exp(np.stack([m - a, m + a], 1)) - EPS, 0.0)
    if audit is not None:
        # Keep m, the solver's offset, floor and threshold. Zero only the
        # directional contrast. This shadow decision never changes the tree.
        symmetric = np.maximum(np.exp(m) - EPS, 0.0)
        changed = _choice(P, g) != _choice(P, np.column_stack([symmetric, symmetric]))
        audit["rerank_asym_flips"] = audit.get("rerank_asym_flips", 0) + int(changed)
    return g


def _cache(A, b, cost, P, backend):
    from bnb_wm.struct_features import StructCache
    import scipy.sparse as sp
    if backend not in ("reference", "native", "verify"):
        raise ValueError(backend)
    sc = StructCache(A, b)
    cache = dict(sc=sc)
    if backend != "native":
        cache.update(Acsr=sp.csr_matrix(A), AT=sp.csr_matrix(A.T),
                     Acsc=sp.csc_matrix(A), deg=np.asarray(A.sum(1)).ravel().astype(float))
    if backend != "reference":
        from tools._dp_kernel import Entities
        if not np.all((A == 0) | (A == 1)):
            raise ValueError("Native DP requires a binary covering matrix")
        W, nz = P["sd"], P["nz"]
        weights = np.vstack([np.vstack((W[key+".weight"].T, W[key+".bias"]))
                             for key in ("rt.0", "ct.0")])
        norm = np.concatenate([nz[k] for k in ("rbm","rcm","rbs","rcs","com","cos")])
        cache["entities"] = Entities(sc.Asp.indptr, sc.Asp.indices, b, cost, weights, norm)
    return cache


def _reference(C, cost, P, sol, node, top, S24, inp):
    nz = P["nz"]
    # stage-5 entity features (as tools/stage5_features.py, amendment F), float32-rounded state as stored
    y = np.asarray(sol["y"], np.float32).astype(np.float64); y[y <= 1e-9] = 0.0
    x = np.asarray(sol["x"], np.float32).astype(np.float64)
    lb, ub = node.var_lb.astype(np.float64), node.var_ub.astype(np.float64)
    r = cost - C["AT"] @ y; r[np.abs(r) <= 1e-6] = 0.0
    s = C["Acsr"] @ x - C["sc"].b
    Pr = np.flatnonzero(y > 1e-6)
    free = lb < ub
    fr = free & (x > 1e-6) & (x < 1 - 1e-6)
    elig = free & ((r > 0) | fr)
    cap = ub - x
    k = len(top)
    Aj = C["Acsc"][:, top].toarray()
    Dm = np.maximum(Aj * x[top][None, :] - s[:, None], 0.0)
    ATD = C["AT"] @ Dm
    Q = ATD * (elig * cap / (EPS_Q + np.maximum(r, 0.0)))[:, None]
    Q[top, np.arange(k)] = 0.0
    Pm = C["Acsr"] @ Q
    xj = S24[:, 0].astype(np.float64)
    base = np.stack([y[Pr], np.log1p(np.maximum(s[Pr], 0)), C["deg"][Pr]], 1)
    base = (base - nz["rbm"]) / nz["rbs"]
    cand = np.stack([Aj[Pr].T, np.log1p(np.maximum(Pm[Pr].T, 0)), Dm[Pr].T], -1)      # (k,|P|,3)
    cand = (cand - nz["rcm"]) / nz["rcs"]
    rows_f = np.concatenate([np.broadcast_to(base, (k,) + base.shape), cand, np.broadcast_to(xj[:, None, None], (k, len(Pr), 1))], -1)
    score = np.where(free & (r != 0), 1.0 / (np.abs(r) + 1e-3), -1.0)
    cols_f, absr = np.empty((k, K_COL, 7)), np.empty((k, K_COL))
    for q in range(k):
        sc = score.copy(); sc[top[q]] = -2.0
        Kc = np.argpartition(-sc, K_COL)[:K_COL]
        co = np.stack([r[Kc], x[Kc], np.log1p(np.maximum(Q[Kc, q], 0)), np.log1p(np.maximum(ATD[Kc, q], 0)), cap[Kc], np.abs(r[Kc])], 1)
        cols_f[q, :, :6] = (co - nz["com"]) / nz["cos"]; cols_f[q, :, 6] = xj[q]
        absr[q] = np.abs(r[Kc])
    g = gains(P, inp, rows_f, np.ones((k, len(Pr))), np.broadcast_to(y[Pr], (k, len(Pr))), Aj[Pr].T > 0, cols_f, absr)
    return g


def _choice(P, g):
    L = np.log(np.maximum(g[:, 0], FLOOR)) + np.log(np.maximum(g[:, 1], FLOOR))
    j = 1 + int(np.argmax(L[1:]))
    i = j if L[j] - L[0] >= P["tau"] else 0
    return i


def _predict(C, cost, P, sol, node, top, X, backend, d):
    nz = P["nz"]
    S24 = C["sc"].features(sol["x"], sol["y"], sol["rc"], top, row_act=sol["slack"])
    inp = (np.concatenate([X, S24[:, P["use"]]], 1) - nz["mu"]) / nz["sd"]
    if backend == "reference":
        return _reference(C, cost, P, sol, node, top, S24, inp)
    pooled = C["entities"].run(sol["x"], sol["y"], node.var_lb, node.var_ub, top)
    g = _head(P, np.concatenate((inp, pooled), axis=1), d if backend == "verify" else None)
    if backend == "verify":
        ref = _reference(C, cost, P, sol, node, top, S24, inp)
        np.testing.assert_allclose(g, ref, atol=1e-10, rtol=1e-9, equal_nan=False)
        if _choice(P, g) != _choice(P, ref):
            raise ArithmeticError("DP branch choice mismatch")
        d["rerank_max_error"] = max(d.get("rerank_max_error", 0.), float(np.max(np.abs(g-ref))))
    return g


def rerank(self, node, lp, frac_idx, default_var, hold, backend="reference"):
    t0 = time.perf_counter()
    P = load()
    F = np.asarray(frac_idx, dtype=np.int64)
    lg = hold["scores"] if backend == "native" else self._last_policy_scores[F].numpy()
    order = np.argsort(-lg, kind="stable")[:3]
    top = F[order]
    assert int(top[0]) == int(default_var)
    d = self._diag
    if getattr(self, "_dp_cache", None) is None:
        tc = time.perf_counter()
        self._dp_cache = _cache(self._A, self._b, self._c, P, backend)
        d["rerank_cache_time"] = time.perf_counter() - tc
    X = np.asarray(hold["X"][order], dtype=np.float64)
    g = _predict(self._dp_cache, self._c, P, lp.sol, node, top, X, backend, d)
    i = _choice(P, g)
    d["rerank_nodes"] = d.get("rerank_nodes", 0) + 1
    d["rerank_changed"] = d.get("rerank_changed", 0) + int(i != 0)
    d["rerank_time"] = d.get("rerank_time", 0.0) + time.perf_counter() - t0
    return int(top[i])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["freeze"]:
        freeze()
