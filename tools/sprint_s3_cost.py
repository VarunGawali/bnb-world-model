"""
Final sprint S3 (docs/research/final-sprint.md): in-solver incremental cost of an
entity-level economic transition scorer (untrained weights; timing only).
Trajectory = A-3 (hook returns A-3's choice). Run alone.

    export PYTHONPATH=. BNB_BASIS_MODE=parent
    python tools/sprint_s3_cost.py --seeds 750460 750461 --nodes 1000 --out results/stage4/sprint_s3.json

Per deep node, six children (A-3's top-3 x up/down):
  rows    all positively priced rows (~141): 8 features incl. candidate replacement pressure
  columns 48 per child, filtered by pressure-derived attractiveness q (down) / 1/|r| (up)
  heads   per-entity MLP 8 -> 32 -> 1 (numpy, batched over the six children), softplus
  gain    ĝ = Σ y_i·slack_i + Σ |r_k|·move_k ; product ranking
Also timed: the existing StructCache feature pass (for the combined figure).
"""
from bnb_wm.threads import limit, runtime_info, check
limit()
import argparse, json, os, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

K_COL, H, NF = 48, 32, 8
UP_PRESSURE = True
EPS = 0.01


def mlp(W, X):
    (W1, b1), (W2, b2) = W
    return np.logaddexp(0.0, np.maximum(X @ W1.T + b1, 0.0) @ W2.T + b2)[..., 0]


def make(model, nodes):
    import torch
    from tools.stage3_collect import make_collector
    from bnb_wm.struct_features import StructCache
    base = make_collector(model, "a3")
    S = type(base)
    rng = np.random.default_rng(0)
    Wr = [(rng.standard_normal((H, NF)) / np.sqrt(NF), np.zeros(H)), (rng.standard_normal((1, H)) / np.sqrt(H), np.zeros(1))]
    Wc = [(rng.standard_normal((H, NF)) / np.sqrt(NF), np.zeros(H)), (rng.standard_normal((1, H)) / np.sqrt(H), np.zeros(1))]

    class Cost(S):
        def _lp_init(self):
            super()._lp_init()
            t = time.perf_counter()
            A = self._A
            self._Acsr = sp.csr_matrix(A); self._Acsc = sp.csc_matrix(A)
            self._AT = sp.csr_matrix(A.T)
            self._rowdeg = np.asarray(A.sum(1)).ravel().astype(float)
            self._sc = StructCache(A, self._b)
            self._t_build = time.perf_counter() - t
            self._T = defaultdict(list)

        def _shallow_rerank(self, node, lp, frac_idx, global_ub, default_var):
            if node.depth <= 3 or len(frac_idx) < 2:
                return default_var
            F = np.asarray(frac_idx, dtype=np.int64)
            lg = self._last_policy_scores[F].numpy()
            top = F[np.argsort(-lg, kind="stable")[:3]]
            sol = lp.sol
            t0 = time.perf_counter()
            # ---------------- entity pipeline (everything below is incremental)
            x = np.asarray(sol["x"], np.float64); y = np.asarray(sol["y"], np.float64)
            r = np.asarray(sol["rc"], np.float64); s = np.asarray(sol["slack"], np.float64) - self._b
            lb, ub = node.var_lb.astype(np.float64), node.var_ub.astype(np.float64)
            P = np.flatnonzero(y > 1e-6)
            free = lb < ub
            fr = free & (x > 1e-6) & (x < 1 - 1e-6)
            elig = free & ((r > 1e-6) | fr)
            denom = EPS + np.maximum(r, 0.0)
            cap = ub - x
            absr = np.abs(r)
            Acsr, AT = self._Acsr, self._AT
            k = len(top)
            Aj = self._Acsc[:, top].toarray()                        # (m, k) candidate columns
            xj = x[top]
            # six children batched: columns [down_0..down_k-1, up_0..up_k-1]
            Ddown = np.maximum(Aj * xj[None, :] - s[:, None], 0.0)
            if UP_PRESSURE:
                Eup = Aj * (1 - xj)[None, :]
                Qdec = (AT @ Eup) * (x * fr)[:, None]
                Qdec[top, np.arange(k)] = 0.0
                Dup = np.maximum(Acsr @ Qdec - s[:, None], 0.0) * (Aj == 0)
            else:                                                      # variant: no up-side 2-step pressure
                Dup = np.zeros_like(Ddown)
            Dm = np.concatenate([Ddown, Dup], 1)                       # (m, 2k)
            ATD = AT @ Dm                                              # (n, 2k)
            Q = ATD * (elig * cap / denom)[:, None]
            Q[np.concatenate([top, top]), np.arange(2 * k)] = 0.0
            Pm = Acsr @ Q                                              # (m, 2k) row pressure
            sides = np.r_[np.ones(k), np.zeros(k)]
            ncol = 2 * k
            Xr = np.empty((ncol, len(P), NF))
            Xr[:, :, 0] = y[P]; Xr[:, :, 1] = s[P]; Xr[:, :, 2] = self._rowdeg[P]
            Xr[:, :, 3] = np.concatenate([Aj, Aj], 1)[P].T; Xr[:, :, 4] = Pm[P].T; Xr[:, :, 5] = Dm[P].T
            Xr[:, :, 6] = np.r_[xj, xj][:, None]; Xr[:, :, 7] = sides[:, None]
            colscore = np.concatenate([Q[:, :k], np.repeat((elig / (absr + 1e-3))[:, None], k, 1)], 1)
            cols = np.argpartition(-colscore, K_COL, axis=0)[:K_COL].T    # (2k, K_COL)
            Xc = np.empty((ncol, K_COL, NF))
            Xc[:, :, 0] = r[cols]; Xc[:, :, 1] = x[cols]; Xc[:, :, 2] = np.take_along_axis(Q.T, cols, 1)
            Xc[:, :, 3] = np.take_along_axis(ATD.T, cols, 1); Xc[:, :, 4] = cap[cols]; Xc[:, :, 5] = absr[cols]
            Xc[:, :, 6] = np.r_[xj, xj][:, None]; Xc[:, :, 7] = sides[:, None]
            wr = y[P]; wc = absr[cols]
            t1 = time.perf_counter()
            gh = (mlp(Wr, Xr) * wr).sum(-1) + (mlp(Wc, Xc) * wc).sum(-1)   # (2k,): down then up
            Lh = np.log(np.maximum(gh[:k], 1e-6)) + np.log(np.maximum(gh[k:], 1e-6))
            ch = int(top[int(np.argmax(Lh))])
            t2 = time.perf_counter()
            self._sc.features(sol["x"], sol["y"], sol["rc"], top, row_act=sol["slack"])
            t3 = time.perf_counter()
            self._T["entity_features"].append(t1 - t0); self._T["entity_inference"].append(t2 - t1)
            self._T["entity_total"].append(t2 - t0); self._T["structcache"].append(t3 - t2)
            self._T["nP"].append(len(P))
            return default_var

    return Cost(model, torch.device("cpu"), base.cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--nodes", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-up-pressure", action="store_true")
    a = ap.parse_args()
    global UP_PRESSURE
    UP_PRESSURE = not a.no_up_pressure
    from bnb_wm.threads import torch_threads
    torch_threads(1)
    os.environ["STAGE3_NODES"] = str(a.nodes)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT
    from tools.run_benchmark import instance
    rows = []
    for seed in a.seeds:
        A, b, c = instance("medium", seed, 0)
        s = make(load_model(CKPT), a.nodes)
        rres = s.solve(A, b, c)
        T = {k: np.asarray(v) for k, v in s._T.items()}
        qd = lambda v: {"median_ms": 1e3 * float(np.median(v)), "p90_ms": 1e3 * float(np.percentile(v, 90))}
        row = dict(seed=seed, nodes=int(rres.n_nodes), deep=len(T["entity_total"]), build_ms=1e3 * s._t_build,
                   nP_median=float(np.median(T["nP"])), **{k: qd(T[k]) for k in ("entity_features", "entity_inference", "entity_total", "structcache")},
                   combined=qd(T["entity_total"] + T["structcache"]))
        rows.append(row)
        print(json.dumps({k: (round(v["median_ms"], 3) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    ti = runtime_info()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows=rows, up_pressure=UP_PRESSURE, threads=ti, thread_violations=check(ti), load1=os.getloadavg()[0],
                   note="untrained weights; timing only; trajectory = A-3; structcache timed warm after the entity pass"),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
