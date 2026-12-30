"""
Stage 3A data collection (docs/research/stage3a-plan.md, approved 2026-12-30
with the user's refinements; theory in docs/research/branch-response-theory.md).

    export PYTHONPATH=. BNB_BASIS_MODE=parent
    python tools/stage3_collect.py --seeds $(seq 1600 1649) --workers 3 \
        --check_seeds 1600 1601 --outdir checkpoints/stage3 \
        --manifest results/stage3/collect_manifest.jsonl

Medium instances, 2,000 nodes, parent basis. Trajectory by seed parity:
even = A-3 (branch on A-3's choice), odd = SB3 (product SB over A-3's top-3,
Stage 2C rule C2SB3). At every deep node (depth > 3, >= 2 fractional) we record,
using only the node's own LP for inputs:

  X        (3, 277)  A-3's exact deep-scorer inputs for its top-3 (anchor h row,
                     anchor z, 21 current-LP features); A-3 logits / top-10
  S        (3, 24)   structural action features (pre-branching; see struct_feats)
  par_*              parent LP state: x, row duals y, reduced costs rc (float32),
                     packed bounds, so any candidate-specific global query can be
                     built later without recollection
  kids     (3, 2)    up / down child of each top-3 candidate (probe LPs on the
                     isolated, cleared probe HiGHS instance; warm from the
                     parent basis): status, raw gain v(j,d) - v, capped gain,
                     nF, integral / closed flags
  comp     (3, 2, 4) raw-gain decomposition with the parent dual y and
                     r = c - A^T y (theory note, section 3), parent bounds l, u:
                     [y^T s' on rows of j, y^T s' on other rows,
                      r+^T (x' - l), r-^T (u - x')], s' = A x' - b;
                     comp_err = sum - raw gain (float64, before any quantisation)
  child_*            successor targets: A-3 at the real child (top-3 ids and
                     logits), rank of the parent's top-3 at the child, the
                     child's 9 observation columns for the parent's top-3 rows
  turnover (3, 2, 3) held-out successor query (never a training target):
                     |F_par & F_child|, |F_child - F_par|, |F_par - F_child|
Gains follow Stage 2 / 2C: infeasible child = cap, cap = U - v (1e6 without U).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit
if __name__ == "__main__":
    _threads_limit()
import argparse, json, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

K = 3
MIN_DEPTH = 4                    # A-3: fresh v3 at depth <= 3, direct scorer below
NODE_LIMIT = int(_os.environ.get("STAGE3_NODES", "2000"))   # override only for smoke tests
OCOLS_N = 9
STRUCT_NAMES = [
    # shared, local
    "x_j", "rc_j", "n_rows_j", "n_tight_rows_j", "sum_y_rows_j", "max_y_rows_j", "mean_slack_rows_j",
    # shared, candidate-specific two-hop (beyond j's own rows)
    "n_nbr_cols", "n_nbr_frac", "sum_x_nbr", "sum_xfrac_nbr", "sum_rcpos_nbr",
    "n_rows_2hop", "sum_y_2hop", "n_tight_2hop",
    # up (x_j -> 1)
    "up_bound_change", "up_y_weighted_extra_cover", "up_freed_nbr_mass",
    # down (x_j -> 0)
    "dn_bound_change", "dn_deficit", "dn_y_weighted_deficit", "dn_n_deficit_rows",
    "dn_n_critical_rows", "dn_repair_rc_estimate",
]


class Fake:
    def __init__(self, nid):
        self.node_id = nid


def struct_feats(Ad, Ar, colcnt, x, y, rc, row_act, b, cand):
    """Pre-branching structural features for each candidate (parent LP only).
    Ad / Ar: the constraint matrix, dense and as scipy CSR (binary for Set Cover)."""
    s = row_act - b
    cand = np.asarray(cand, np.int64)
    k = len(cand)
    xj = x[cand]
    M = Ad[:, cand] > 0                                       # rows of each candidate (m, k)
    Mf = M.astype(np.float64)
    nr = colcnt[cand]
    tight = s < 1e-6
    sy = y @ Mf
    rcp = np.maximum(rc, 0.0)
    cov = np.asarray(Ar.T @ Mf)                               # shared rows with each candidate (n, k)
    nb = cov > 0
    nb[cand, np.arange(k)] = False
    nbf = nb.astype(np.float64)
    xf = x * (1 - x)
    R2 = (np.asarray(Ar @ nbf) > 0) & ~M
    R2f = R2.astype(np.float64)
    ov = cov / colcnt[:, None]
    dfc = np.maximum(0.0, xj[None, :] - s[:, None]) * Mf      # coverage shortfall when x_j -> 0
    crit = ((row_act[:, None] - xj[None, :]) < 1e-9) & M
    # cheapest alternative cover (positive reduced cost) of each deficit row, excluding j
    rows, ts = np.nonzero(dfc > 1e-9)
    rep = np.zeros(k)
    if len(rows):
        st, en = Ar.indptr[rows], Ar.indptr[rows + 1]
        ln = en - st
        idx = np.repeat(st - np.cumsum(np.r_[0, ln[:-1]]), ln) + np.arange(ln.sum())
        cols = Ar.indices[idx]
        val = np.where((cols != np.repeat(cand[ts], ln)) & (x[cols] < 1 - 1e-9), rcp[cols], np.inf)
        mn = np.minimum.reduceat(val, np.r_[0, np.cumsum(ln)[:-1]])
        np.add.at(rep, ts, np.where(np.isfinite(mn), dfc[rows, ts] * mn, 0.0))
    out = np.stack([
        xj, rc[cand], nr, tight @ Mf, sy, np.where(M, y[:, None], 0.0).max(0), (s @ Mf) / np.maximum(nr, 1),
        nbf.sum(0), ((np.abs(x - np.round(x)) > 1e-6) @ nbf), x @ nbf, xf @ nbf, rcp @ nbf,
        R2f.sum(0), y @ R2f, tight @ R2f,
        1 - xj, (1 - xj) * sy, (x[:, None] * ov * nbf).sum(0),
        xj, dfc.sum(0), y @ dfc, (dfc > 1e-9).sum(0), crit.sum(0), rep], 1)
    return out.astype(np.float32)


def decompose(A, b, y, r, lb, ub, Rmask, xc, objc, v):
    """Raw-gain decomposition with the parent dual (theory note, section 3)."""
    sp = A @ xc - b
    rp, rn = np.maximum(r, 0.0), np.maximum(-r, 0.0)
    comp = np.array([float(y[Rmask] @ sp[Rmask]), float(y[~Rmask] @ sp[~Rmask]),
                     float(rp @ (xc - lb)), float(rn @ (ub - xc))])
    return comp, float(comp.sum() - (objc - v))


def make_collector(model, traj):
    from tools.latent_prop_solver import make_solver
    base = make_solver(model, "P2", NODE_LIMIT, 1e9, anchor=3, shallow_rerank="c2_sb", rerank_k=K)
    S = type(base)
    fv = S._arm_choice
    net = dict(zip(fv.__code__.co_freevars, (c.cell_contents for c in fv.__closure__)))["net"]

    class Collect(S):
        def _lp_init(self):
            super()._lp_init()
            self._rec, self._hid = [], -1
            A = self._A
            self._Rj = [np.flatnonzero(A[:, j]) for j in range(A.shape[1])]
            self._Ar = sp.csr_matrix(A)
            self._colcnt = np.maximum((A != 0).sum(0), 1).astype(np.float64)

        def _inputs(self, node, F, top):
            """A-3's exact deep-scorer inputs for the top candidates (as in _arm_choice, mode A)."""
            path = [node.node_id]
            while self._meta[path[0]]["depth"] > 3:
                path.insert(0, self._meta[path[0]]["par"])
            Aid, steps = path[0], path[1:]
            acts = np.array([self._meta[j]["var"] for j in steps], dtype=np.int64)
            U = np.unique(np.concatenate([F, acts]))
            pos = {int(v): i for i, v in enumerate(U)}
            hA = self._meta[Aid]["h"][torch.as_tensor(U)]; zA = self._meta[Aid]["z"]
            f = self._feat(steps[-1], U)
            ti = torch.as_tensor([pos[int(j)] for j in top])
            X = torch.cat([hA[ti], zA.expand(len(ti), -1), f[ti]], -1).float()
            return X

        def _a3_child(self, parent, j, d, r, lb, ub, Fc):
            hid = self._hid; self._hid -= 1
            self._meta[hid] = dict(par=int(parent.node_id), var=int(j), dir=d, depth=int(parent.depth) + 1,
                                   obs=self._obs(r.sol, lb, ub), obj=float(r.obj), h=None, z=None)
            try:
                _, lg = self._arm_choice(Fake(hid), Fc, logits=True)
            finally:
                obs = self._meta[hid]["obs"]
                del self._meta[hid]
            return lg.detach().numpy().astype(np.float64), obs

        def _shallow_rerank(self, node, lp, frac_idx, global_ub, default_var):
            if node.depth <= 3 or len(frac_idx) < 2:
                return default_var
            T0 = time.perf_counter()
            A, b, c = self._A, self._b, self._c
            F = np.asarray(frac_idx, dtype=np.int64)
            sc = self._last_policy_scores
            lg = sc[torch.as_tensor(F)].detach().cpu().numpy().astype(np.float64)
            order = F[np.argsort(-lg, kind="stable")]
            top = [int(j) for j in order[:K]]
            rank = {j: i for i, j in enumerate(top)}
            assert top[0] == int(default_var), "A-3's top-1 must be the solver's default choice"
            v = float(lp.obj)
            Uv = float(global_ub) if np.isfinite(global_ub) else None
            cap = max(Uv - v, 1e-6) if Uv is not None else 1e6
            sol = lp.sol
            x, y = np.asarray(sol["x"], np.float64), np.asarray(sol["y"], np.float64)
            lb0, ub0 = node.var_lb.astype(np.float64), node.var_ub.astype(np.float64)
            r = c - A.T @ y
            dual_res = v - float(b @ y + np.maximum(r, 0) @ lb0 - np.maximum(-r, 0) @ ub0)
            rc_err = float(np.abs(np.asarray(sol["rc"]) - r).max())
            row_act = np.asarray(sol["slack"], np.float64)            # HiGHS row activity
            # inputs (and a replay check against A-3's own logits)
            X = self._inputs(node, F, top)
            with torch.no_grad():
                lx = net.direct(X).squeeze(-1).numpy().astype(np.float64)
            in_err = float(np.abs(lx - lg[np.argsort(-lg, kind="stable")[:len(top)]]).max())
            t1 = time.perf_counter()
            Sf = struct_feats(A, self._Ar, self._colcnt, x, y, np.asarray(sol["rc"], np.float64), row_act, b, top)
            t_struct = time.perf_counter() - t1
            Fset = set(F.tolist())
            nk = (len(top), 2)
            st = np.full(nk, 2, np.int8); graw = np.full(nk, np.nan); gcap = np.full(nk, np.nan, np.float32)
            nFc = np.full(nk, -1, np.int32); integ = np.zeros(nk, bool); closed = np.zeros(nk, bool)
            comp = np.full(nk + (4,), np.nan); cerr = np.full(nk, np.nan)
            ca3 = np.full(nk + (K,), -1, np.int32); ca3l = np.full(nk + (K,), np.nan, np.float32)
            crank = np.full(nk + (K,), -1, np.int32); cobs = np.full(nk + (K, OCOLS_N), np.nan, np.float32)
            turn = np.full(nk + (3,), -1, np.int32)
            t_probe = t_child = 0.0
            for t, j in enumerate(top):
                Rmask = np.zeros(A.shape[0], bool); Rmask[self._Rj[j]] = True
                for side, up in enumerate((True, False)):
                    lb, ub = lb0.copy(), ub0.copy()
                    if up:
                        lb[j] = 1.0
                    else:
                        ub[j] = 0.0
                    tp = time.perf_counter()
                    rr, s_ = self._spec_lp(lb, ub, lp.basis)
                    t_probe += time.perf_counter() - tp
                    if s_ == "infeasible":
                        st[t, side] = 1; gcap[t, side] = cap; continue
                    if s_ != "ok":
                        continue
                    st[t, side] = 0
                    xc = np.asarray(rr.x, np.float64)
                    graw[t, side] = float(rr.obj) - v
                    gcap[t, side] = min(max(graw[t, side], 0.0), cap)
                    comp[t, side], cerr[t, side] = decompose(A, b, y, r, lb0, ub0, Rmask, xc, float(rr.obj), v)
                    fr = np.abs(xc - np.round(xc)); fr[lb == ub] = 0
                    Fc = np.flatnonzero(fr > 1e-6).astype(np.int64)
                    nFc[t, side] = len(Fc)
                    integ[t, side] = len(Fc) == 0
                    closed[t, side] = integ[t, side] or (Uv is not None and rr.obj >= Uv - 1e-9)
                    Fcs = set(Fc.tolist())
                    turn[t, side] = [len(Fset & Fcs), len(Fcs - Fset), len(Fset - Fcs)]
                    tc = time.perf_counter()
                    if len(Fc) >= 1:
                        clg, obs = self._a3_child(node, j, 1.0 if up else -1.0, rr, lb, ub, Fc)
                        o = Fc[np.argsort(-clg, kind="stable")]
                        ca3[t, side, :min(K, len(o))] = o[:K]
                        ca3l[t, side, :min(K, len(o))] = np.sort(clg)[::-1][:K]
                        rk = {int(k): i for i, k in enumerate(o)}
                        crank[t, side] = [rk.get(int(k), -1) for k in top] + [-1] * (K - len(top))
                    else:
                        obs = self._obs(rr.sol, lb, ub)
                    cobs[t, side, :len(top)] = obs[top]
                    t_child += time.perf_counter() - tc
            # trajectory policy
            if traj == "sb3":
                res = [j for t, j in enumerate(top) if st[t, 0] < 2 and st[t, 1] < 2]
                P = {j: max(float(gcap[rank[j], 0]), 1e-6) * max(float(gcap[rank[j], 1]), 1e-6) for j in res}
                choice = max(res, key=lambda j: (P[j], -rank[j])) if res else int(default_var)
            else:
                choice = int(default_var)
            pad = lambda a, fill: np.concatenate([a, np.full((K - len(a),) + a.shape[1:], fill, a.dtype)]) if len(a) < K else a
            k10 = order[:10]
            self._rec.append(dict(
                node=int(node.node_id), depth=int(node.depth), nF=len(F), v=v, U=np.nan if Uv is None else Uv, cap=cap,
                choice=choice, top=pad(np.array(top, np.int64), -1),
                a3_top10=np.concatenate([k10, np.full(10 - len(k10), -1)]).astype(np.int32),
                a3_logit10=np.concatenate([np.sort(lg)[::-1][:10], np.full(max(0, 10 - len(lg)), np.nan)]).astype(np.float32),
                X=pad(X.numpy(), np.nan), S=pad(Sf, np.nan), in_err=in_err, dual_res=dual_res, rc_err=rc_err,
                par_x=x.astype(np.float32), par_y=y.astype(np.float32), par_rc=np.asarray(sol["rc"], np.float32),
                par_bits=np.packbits(np.stack([lb0 > 0.5, ub0 < 0.5])),
                kid_status=pad(st, 2), kid_graw=pad(graw, np.nan), kid_gcap=pad(gcap, np.nan), kid_nF=pad(nFc, -1),
                kid_integral=pad(integ, False), kid_closed=pad(closed, False), comp=pad(comp, np.nan), comp_err=pad(cerr, np.nan),
                child_a3=pad(ca3, -1), child_a3_logit=pad(ca3l, np.nan), child_rank_of_top=pad(crank, -1),
                child_obs_top=pad(cobs, np.nan), turnover=pad(turn, -1),
                t_struct=t_struct, t_probe=t_probe, t_child=t_child, t_total=time.perf_counter() - T0))
            return choice

    return Collect(model, torch.device("cpu"), base.cfg)


def _job(args):
    seed, outdir, check = args
    from bnb_wm.threads import torch_threads, runtime_info, check as tcheck
    torch_threads(1)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT, make_solver
    from tools.run_benchmark import instance, instance_hash
    traj = "a3" if seed % 2 == 0 else "sb3"
    A, b, c = instance("medium", seed, 0)
    s = make_collector(load_model(CKPT), traj)
    t0 = time.perf_counter(); r = s.solve(A, b, c); wall = time.perf_counter() - t0
    d = r.diagnostics or {}
    rec = s._rec
    arrays = {k: np.stack([x[k] for x in rec]) for k in rec[0]}
    path = Path(outdir) / f"medium_{seed}.npz"
    np.savez_compressed(path, **arrays, struct_names=np.array(STRUCT_NAMES))
    ok = arrays["kid_status"] == 0
    ce = np.abs(arrays["comp_err"][ok])
    out = dict(seed=seed, traj=traj, sha=instance_hash(A, b, c), nodes=int(r.n_nodes), bound=d.get("global_lb"),
               obj=float(r.objective) if np.isfinite(r.objective) else None, wall=wall,
               main_iters=int(getattr(s._lp, "lp_iters", 0)), n_rec=len(rec), file=str(path),
               file_mb=path.stat().st_size / 2 ** 20,
               spec={k: v for k, v in d.items() if k.startswith("spec_")},
               kid_status_counts={int(k): int(v) for k, v in zip(*np.unique(arrays["kid_status"], return_counts=True))},
               comp_err_max=float(ce.max()) if ce.size else None, comp_err_p99=float(np.quantile(ce, 0.99)) if ce.size else None,
               comp_min=float(np.nanmin(arrays["comp"])), dual_res_max=float(np.abs(arrays["dual_res"]).max()),
               rc_err_max=float(arrays["rc_err"].max()), in_err_max=float(arrays["in_err"].max()),
               t_struct_ms=1e3 * float(np.median(arrays["t_struct"])), t_probe_ms=1e3 * float(np.median(arrays["t_probe"])),
               t_child_ms=1e3 * float(np.median(arrays["t_child"])), t_total_ms=1e3 * float(np.median(arrays["t_total"])),
               basis_mode=_os.environ.get("BNB_BASIS_MODE", "parent"), timed_alone=bool(check))
    if check:     # labels must equal the solver's own probes: compare with the plain arm's trajectory
        arm = "A3" if traj == "a3" else "C2SB3"
        p = make_solver(load_model(CKPT), "P2", NODE_LIMIT, 1e9, anchor=3,
                        **({} if traj == "a3" else dict(shallow_rerank="c2_sb", rerank_k=K)))
        rp = p.solve(A, b, c)
        out["check"] = dict(arm=arm, nodes=int(rp.n_nodes), bound=(rp.diagnostics or {}).get("global_lb"),
                            main_iters=int(getattr(p._lp, "lp_iters", 0)))
        out["check_identical"] = (out["check"]["nodes"] == out["nodes"] and out["check"]["bound"] == out["bound"]
                                  and out["check"]["main_iters"] == out["main_iters"])
    ti = runtime_info()
    out.update(threads=ti, thread_violations=tcheck(ti), load1=_os.getloadavg()[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--check_seeds", type=int, nargs="*", default=[], help="run alone first, with the trajectory check")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    man = Path(a.manifest); man.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in open(man)} if man.exists() else set()
    ctx = get_context("spawn")

    def write(r):
        with open(man, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(r["seed"], r["traj"], r["nodes"], r["n_rec"], f"{r['wall']:.0f}s", f"comp_err_max={r['comp_err_max']}",
              f"in_err={r['in_err_max']:.1e}", r.get("check_identical"), f"viol={r['thread_violations']}", flush=True)

    for s in a.check_seeds:                       # alone, timed, with the trajectory check
        if s not in done:
            with ctx.Pool(1, maxtasksperchild=1) as pool:
                write(pool.apply(_job, ((s, a.outdir, True),)))
            done.add(s)
    rest = [s for s in a.seeds if s not in done]
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, [(s, a.outdir, False) for s in rest]):
            write(r)


if __name__ == "__main__":
    main()
