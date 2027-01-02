"""
Stage 3A end-to-end incremental cost check (docs/research/stage3a-plan.md §10).

    export PYTHONPATH=. BNB_BASIS_MODE=parent
    python tools/stage3_overhead.py --seeds 750460 750461 --nodes 1000 \
        --out results/stage3/overhead.json

Runs the plain A-3 search (trajectory unchanged: the hook always returns A-3's
choice) and, at every deep node (depth > 3, >= 2 fractional), times the full
incremental pipeline a learned predictor would add, inside the solver:

  features   StructCache.features on A-3's top-3 (HiGHS row activity reused;
             repair term on / off on alternating cycles, to measure its cost) (static cache built once per
             instance; build time reported separately)
  convert    gather A-3's 277 inputs for the top-3 from the A-3 call's own
             tensors, concatenate with the 24 structural features, normalise,
             to float32 numpy
  head       numpy forward of arm B / C / D / G at width 128 (untrained weights;
             ReLU; D/G direction term folded into a per-direction bias)
  rank       product of the predicted gains, ties by A-3 rank, argmax

`x_recompute` additionally times rebuilding the 277 inputs from scratch
(`_inputs`), the worst case if A-3's own tensors were not reusable.
Arms are timed in rotating order at each node. Run alone (one timed process).
"""
from bnb_wm.threads import limit, runtime_info, check
limit()
import argparse, json, os, time
from pathlib import Path

import numpy as np

K, H, HL = 3, 128, 88       # B/C width 128; D/G width 88 (parameter-matched, ~55k each)
SHARED = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]    # 13 shared structural features (non-degenerate)
UP, DN = [16, 17], [19, 20, 21]                          # direction-specific
USE = SHARED + UP + DN                                   # 18 informative features (stage3a-plan.md §10)
D_IN = 277 + len(USE)                                    # B / C: flat input
D_ENC = 277 + len(SHARED)                                # D / G encoder input
N_PHI = len(UP) + len(DN)


def gelu(x):          # activation: ReLU for every arm (cheapest cold-cache numpy op; training uses the same)
    return np.maximum(x, 0.0)


def mk(rng, o, i):
    return (rng.standard_normal((o, i)) / np.sqrt(i)).astype(np.float32), np.zeros(o, np.float32)


def heads(rng):
    W = {}
    for a, out in (("B", 1), ("C", 2)):
        W[a] = [mk(rng, H, D_IN), mk(rng, H, H), mk(rng, out, H)]
    for a, out in (("D", 1), ("G", 3)):
        W[a] = dict(enc=mk(rng, HL, D_ENC), phi=mk(rng, HL, N_PHI)[0],
                    act=(rng.standard_normal((2, HL)) * 0.1).astype(np.float32),
                    T1=mk(rng, HL, 2 * HL), T2=mk(rng, HL, HL), dec1=mk(rng, HL, HL), dec2=mk(rng, out, HL))
        T1, b1 = W[a]["T1"]
        W[a]["T1s"] = np.ascontiguousarray(T1[:, :HL])
        W[a]["dirbias"] = (W[a]["act"] @ T1[:, HL:].T + b1).astype(np.float32)
    W["n_params"] = {a: int(sum(np.asarray(t).size for v in (W[a] if isinstance(W[a], list) else
                     [W[a][k] for k in ("enc", "phi", "act", "T1", "T2", "dec1", "dec2")])
                     for t in (v if isinstance(v, tuple) else (v,)))) for a in "BCDG"}
    return W


def run_direct(P, x, two):
    (W1, b1), (W2, b2), (W3, b3) = P
    y = gelu(gelu(x @ W1.T + b1) @ W2.T + b2) @ W3.T + b3
    return y[:, 0] if not two else 2 * y[:, 0]                 # C: log product = 2m


def run_latent(P, x, phi, comps):
    """s = enc(x); s'_d = LN(s + T2(gelu(T1 [s, e_d, phi_d]))); g_d = softplus(dec(s'_d)).
    x: X (277) + shared structural features; phi_d: the direction's own structural
    features (up: 2, down: 3, zero-padded to 5). T1 [s, e_d, phi_d] =
    T1_s s + T1_phi phi_d + (T1_a e_d + b1): the direction term is a precomputed
    per-direction bias (same function as the concat form, no 6-row concat)."""
    We, be = P["enc"]
    s = gelu(x @ We.T + be)                                    # (3, H)
    h1 = gelu((s @ P["T1s"].T)[:, None, :] + phi @ P["phi"].T + P["dirbias"][None])   # (3, 2, H)
    (W2, b2) = P["T2"]
    u = s[:, None, :] + h1 @ W2.T + b2                         # (3, 2, H)
    mu, var = u.mean(-1, keepdims=True), u.var(-1, keepdims=True)
    s2 = (u - mu) / np.sqrt(var + 1e-5)
    (D1, d1), (D2, d2) = P["dec1"], P["dec2"]
    g = np.logaddexp(0, gelu(s2 @ D1.T + d1) @ D2.T + d2)      # softplus: nonnegative, (3, 2, out)
    g = g.sum(-1)                                              # G: total = sum of components; D: out = 1
    return np.log(g[:, 0] + 1e-6) + np.log(g[:, 1] + 1e-6)


def make(model, nodes, W, mu, sd):
    import torch
    from tools.latent_prop_solver import make_solver
    from tools.stage3_collect import make_collector
    from bnb_wm.struct_features import StructCache
    base = make_collector(model, "a3")              # reuses A-3 (P2, anchor 3) with scores exposed
    S = type(base)                                  # collector class (for _inputs); its hook is replaced

    class Over(S):
        def _lp_init(self):
            super()._lp_init()
            t = time.perf_counter()
            self._sc = StructCache(self._A, self._b)
            self._t_cache = time.perf_counter() - t
            from collections import defaultdict
            self._T = defaultdict(list)
            self._k = 0

        def _shallow_rerank(self, node, lp, frac_idx, global_ub, default_var):
            if node.depth <= 3 or len(frac_idx) < 2:
                return default_var
            F = np.asarray(frac_idx, dtype=np.int64)
            sc = self._last_policy_scores
            lg = sc[torch.as_tensor(F)].numpy()
            order = np.argsort(-lg, kind="stable")[:K]
            top = F[order]
            sol = lp.sol
            # one arm per node (rotating), so every stage is measured as it would run:
            # first touch after the node's LP solve; repair term on / off on alternate cycles
            a = "BCDG"[self._k % 4]
            rep = (self._k // 4) % 2 == 0
            self._k += 1
            t0 = time.perf_counter()
            Sf = self._sc.features(sol["x"], sol["y"], sol["rc"], top, row_act=sol["slack"], repair=rep)
            t1 = time.perf_counter()
            Xt = self._lastX                                   # A-3's own inputs for all F (rows in F order)
            xf = ((np.concatenate([Xt[order], Sf[:, USE]], 1) - mu) / sd).astype(np.float32)
            if a in "DG":
                x = np.ascontiguousarray(xf[:, :D_ENC])
                phi = np.zeros((len(top), 2, N_PHI), np.float32)
                phi[:, 0, :len(UP)] = xf[:, D_ENC:D_ENC + len(UP)]
                phi[:, 1, len(UP):] = xf[:, D_ENC + len(UP):]
            t2 = time.perf_counter()
            p = (run_direct(W[a], xf, a == "C") if a in "BC" else run_latent(W[a], x, phi, a == "G"))
            t3 = time.perf_counter()
            ch = int(top[np.lexsort((np.arange(len(top)), -p))[0]])
            t4 = time.perf_counter()
            tag = "rep" if rep else "norep"
            self._T[f"features_{tag}"].append(t1 - t0); self._T["convert"].append(t2 - t1)
            self._T[a].append(t3 - t2); self._T["rank"].append(t4 - t3)
            self._T[f"pipeline_{a}_{tag}"].append(t4 - t0)
            t5 = time.perf_counter()
            Xr = self._inputs(node, F, [int(j) for j in top]).numpy()
            self._T["x_recompute"].append(time.perf_counter() - t5)
            self._xerr = max(getattr(self, "_xerr", 0.0), float(np.abs(Xr - Xt[order]).max()))
            self._T["n_frac"].append(len(F))
            return default_var

    fv = S._arm_choice
    net = dict(zip(fv.__code__.co_freevars, (c.cell_contents for c in fv.__closure__)))["net"]
    o = Over(model, torch.device("cpu"), base.cfg)
    # keep A-3's own deep-scorer inputs (rows in F order) for reuse; in-process hook only
    net.direct.register_forward_hook(lambda m, inp, out: setattr(o, "_lastX", inp[0].detach().numpy()))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--nodes", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from bnb_wm.threads import torch_threads
    torch_threads(1)
    os.environ["STAGE3_NODES"] = str(a.nodes)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT
    from tools.run_benchmark import instance
    rng = np.random.default_rng(0)
    W = heads(rng)
    mu, sd = np.zeros(D_IN, np.float32), np.ones(D_IN, np.float32)
    res = []
    for seed in a.seeds:
        A, b, c = instance("medium", seed, 0)
        s = make(load_model(CKPT), a.nodes, W, mu, sd)
        r = s.solve(A, b, c)
        T = {k: np.asarray(v) for k, v in s._T.items()}
        q = lambda v: {"median_ms": 1e3 * float(np.median(v)), "p90_ms": 1e3 * float(np.percentile(v, 90)),
                       "mean_ms": 1e3 * float(v.mean())}
        row = dict(seed=seed, nodes=int(r.n_nodes), x_reuse_err=s._xerr, deep_nodes=len(T["convert"]),
                   cache_build_ms=1e3 * s._t_cache, **{k: q(v) for k, v in sorted(T.items()) if k != "n_frac"})
        res.append(row)
        print(json.dumps({k: (round(v["median_ms"], 3) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    ti = runtime_info()
    out = dict(rows=res, n_params=W["n_params"], widths=dict(B=H, C=H, D=HL, G=HL), threads=ti, thread_violations=check(ti), load1=os.getloadavg()[0],
               note="untrained weights; timing only; trajectory = A-3")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
