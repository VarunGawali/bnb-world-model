"""
CPU test 5 — integrated solver test of cheap deep-node branching
(results/latent_corr/solver_preregistration.md).

All arms: exact B&B over HiGHS, best-bound, no cuts, no dives, v3 policy on a
fresh encoding at depth <= 6. Below depth 6:
  P0 hybrid   PC-0 (current deployment)
  P1 full     fresh encoder + v3 at every node
  P2 anchor   Stage B arm A: depth-6 ancestor's (h, z) + current LP inputs -> direct scorer
  P3 copy     Stage B arm B: recursive copy + correction from the depth-6 anchor
  P4 dyn      Stage B arm C: recursive pretrained dynamics + correction
  P5 trans    Stage B arm D: recursive new transition + correction
Stage B heads, training seed 0, as fitted (no retuning). Recursive arms are
recomputed lazily from the anchor along the real path over (candidates of the
node ∪ path actions) — exactly the computation validated offline.
Per processed node we log [nodes, LB, UB, open, cumulative LP iterations, t].

python tools/latent_prop_solver.py --seeds 750061 ... --out results/latent_corr/solver_medium.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit  # before numpy/torch: BLAS pools size at load
if __name__ == "__main__":  # only as an entry point; importing this module changes nothing
    _threads_limit()
import argparse, json, os, pickle, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from tools.latent_corr_fit import OCOLS
from tools.latent_corr_stageB import HEADS, ArmNet

CKPT = "checkpoints/v3/joint/phase4_best.pt"
ARMS = {"P0": "hybrid", "P1": "full", "P2": "A", "P3": "B", "P4": "C", "P5": "D", "P6": "R"}
ANCHOR = 6
HEAD_SEED = 0


def _stage2c_rerank(self, node, lp, frac_idx, global_ub, default_var):
    """Stage 2C (results/latent_corr/stage2c_preregistration.md): scoring rules
    over A-3's top-k (k = cfg.rerank_k) with gains defined as in Stage 2
    (tools/stage2_screen.py): g = min(max(child LP - v, 0), cap), infeasible child
    = cap, cap = U - v (1e6 without an incumbent).

    c2_sb   g0 * g1                     (product SB, capped gains)
    c2_sum  g0 + g1
    c2_off  (g0 + m)(g1 + m), m = weaker gain of the c2_sb winner (common to all)
    c2_add  prod over sides of min(cap, g_a[side] + min g_b), b = product-SB best
            other shortlist candidate (parent information only)
    c2_ex2  prod over sides of min(cap, gc + min g(b | child)), b = the inherited
            shortlist candidate (fractional at the child) with the best exact child
            product; closed child (infeasible / no fractional / >= U) = cap;
            no inherited candidate: the child's most fractional variable.
    Ties: c2_ex2 and c2_add break ties by the product score, then all rules by
    A-3's rank. Candidates with an unresolved probe are dropped; if none remain
    A-3's choice is kept. Probes never touch incumbents or the main LP."""
    cfg, mode = self.cfg, self.cfg.shallow_rerank
    t0 = time.perf_counter()
    sc = self._last_policy_scores
    ft = torch.as_tensor(frac_idx, dtype=torch.long)
    order = frac_idx[np.argsort(-sc[ft].detach().cpu().numpy(), kind="stable")]
    top = [int(j) for j in order[: cfg.rerank_k]]
    rank = {j: i for i, j in enumerate(top)}
    v = float(lp.obj)
    U = float(global_ub) if np.isfinite(global_ub) else None
    cap = max(U - v, 1e-6) if U is not None else 1e6
    EPS = 1e-6
    d = self._diag

    def bounds(j, up, lb0, ub0):
        lb, ub = lb0.copy(), ub0.copy()
        if up:
            lb[j] = 1.0
        else:
            ub[j] = 0.0
        return lb, ub

    def gain(r, st):
        if st == "infeasible":
            return cap
        if st != "ok":
            return None
        return min(max(float(r.obj) - v, 0.0), cap)

    g, kids = {}, {}
    for j in top:
        gj, kj = [], []
        for up in (True, False):
            lb, ub = bounds(j, up, node.var_lb, node.var_ub)
            r, st = self._spec_lp(lb, ub, lp.basis)
            gj.append(gain(r, st)); kj.append((r, st, lb, ub))
        if None not in gj:
            g[j], kids[j] = gj, kj
    P = {j: max(a, EPS) * max(b, EPS) for j, (a, b) in g.items()}
    scores = {}
    if g:
        sb = max(g, key=lambda j: (P[j], -rank[j]))
        if mode == "c2_sb":
            scores = {j: (P[j],) for j in g}
        elif mode == "c2_sum":
            scores = {j: (g[j][0] + g[j][1],) for j in g}
        elif mode == "c2_off":
            m = min(g[sb])
            scores = {j: ((g[j][0] + m) * (g[j][1] + m),) for j in g}
        elif mode == "c2_add":
            for a in g:
                oth = [b for b in g if b != a]
                kb = max(oth, key=lambda b: (P[b], -rank[b])) if oth else None
                W = [min(cap, g[a][s] + (min(g[kb]) if kb is not None else 0.0)) for s in (0, 1)]
                scores[a] = (max(W[0], EPS) * max(W[1], EPS), P[a])
        elif mode == "c2_ex2":
            for a in g:
                W, ok = [], True
                for r, st, lb, ub in kids[a]:
                    if st == "infeasible":
                        W.append(cap); continue
                    fr = np.abs(r.x - np.round(r.x)); fr[lb == ub] = 0
                    Fc = np.flatnonzero(fr > 1e-6)
                    if len(Fc) == 0 or (U is not None and r.obj >= U - 1e-9):
                        W.append(cap); continue
                    gc = float(r.obj) - v
                    pool = [b for b in top if b != a and fr[b] > 1e-6]
                    if not pool:
                        pool = [int(Fc[np.argmax(fr[Fc])])]
                        d["c2_ex2_fallback"] = d.get("c2_ex2_fallback", 0) + 1
                    best = None
                    for b in pool:
                        x = []
                        for up in (True, False):
                            lb2, ub2 = bounds(b, up, lb, ub)
                            r2, st2 = self._spec_lp(lb2, ub2, r.basis)
                            x.append(gain(r2, st2))
                        if None in x:
                            ok = False; break
                        cg = [max(y - gc, 0.0) if y < cap - 1e-9 else cap - gc for y in x]
                        key = (max(cg[0], EPS) * max(cg[1], EPS), -rank.get(b, 1e9))
                        if best is None or key > best[0]:
                            best = (key, min(cap, gc + min(cg)))
                    if not ok:
                        break
                    W.append(best[1])
                if ok:
                    scores[a] = (max(W[0], EPS) * max(W[1], EPS), P[a])
        else:
            raise ValueError(mode)
    if not scores:
        best_var = default_var
        d["rerank_fallback"] = d.get("rerank_fallback", 0) + 1
    else:
        best_var = max(scores, key=lambda j: (scores[j], -rank[j]))
    d["rerank_nodes"] = d.get("rerank_nodes", 0) + 1
    d["rerank_changed"] = d.get("rerank_changed", 0) + int(best_var != default_var)
    d["rerank_time"] = d.get("rerank_time", 0.0) + time.perf_counter() - t0
    return best_var


def make_solver(model, arm, node_limit, time_limit, inc=None, verify=False, anchor=ANCHOR,
                root_dive="none", dive_every=0, dive_time_frac=0.10, shallow_rerank="none", rerank_k=5,
                root_cuts=None, hide_cuts=False, dp_backend="reference"):
    """inc: None = candidate-only replay from the anchor (registered method);
    "fp32"/"fp16" = incremental full-variable propagation: each processed deep
    node caches its corrected (h, z, tokens) and a child advances one step.
    verify: compute both, branch on the replay choice, log agreement / logit error."""
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    mode = ARMS[arm]
    stats = pickle.load(open(HEADS / "stats.pkl", "rb"))
    mu, sd = torch.as_tensor(stats["mu"]), torch.as_tensor(stats["sd"])
    net = None
    if mode in ("A", "B", "C", "D", "R"):
        chosen = json.load(open(HEADS / "chosen.json"))
        net = ArmNet(mode, 128, len(stats["mu"]), stats, HEAD_SEED)
        net.load_state_dict(torch.load(HEADS / f"{mode}_{HEAD_SEED}_{chosen[mode]}.pt")); net.eval()
    rdyn = None
    if mode == "R":                     # frozen random-init dynamics, as in Stage B (same seed)
        from tools.latent_corr_stageB import random_dynamics
        rdyn = random_dynamics(model.dynamics)
    DYNMODES = ("C", "R")
    rerank_on = shallow_rerank != "none"
    s3e_hold = {}
    if shallow_rerank.startswith("s3e_") or shallow_rerank == "dp":    # keep A-3's own deep-scorer inputs (rows in F order)
        # Native DP only needs the three shortlisted rows converted to float64.
        def capture(m, inp, out):
            rows = inp[0].detach().numpy()
            s3e_hold["X"] = rows if dp_backend != "reference" else rows.astype(np.float64)
        net.direct.register_forward_hook(capture)

    class S(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            if os.environ.get("LPS_HIGHS_THREADS"):
                self._lp._model.setOptionValue("threads", int(os.environ["LPS_HIGHS_THREADS"]))
            self._iter_log, self._meta = [], {}
            self._last_obs = None
            self._tprop, self._nprop, self._nenc = 0.0, 0, 0
            self._tok = {}
            self._prof = defaultdict(float)   # profiling only; no effect on decisions
            self._state, self._kids = {}, {}   # incremental: node -> (h, zc, tok); node -> children left
            self._live_bytes, self._peak_bytes, self._peak_states = 0, 0, 0
            self._ver = []                      # verify: (agree, max |logit diff| on candidates)
            if root_cuts is not None:           # E3: commit a fixed set of valid root cuts as global rows
                from bnb_wm.solver.lp_backend import CutRecord
                f = np.load(root_cuts[0])
                idx = f[f"set_{root_cuts[1]}"]
                W, h = f["W"], f["h"]
                self._lp.commit_cuts([CutRecord(W[i].astype(np.float64), float(h[i]), "parity") for i in idx])
                self._diag["root_cuts"] = int(len(idx))
                if hide_cuts:                   # E3.1: encoder graph and row features from the original rows only
                    self._hide = True
                    self._lp_aug_visible = self._lp.augmented_A_b
                    self._lp.augmented_A_b = lambda: (self._A, self._b)
                    self._e31 = []

        def _rows_only(self, sol):
            """E3.1: restrict row-level LP features to the original rows (LP solution itself unchanged)."""
            if not getattr(self, "_hide", False):
                return sol
            m0 = self._A.shape[0]
            sol = dict(sol)
            for k in ("slack", "y"):
                sol[k] = np.asarray(sol[k])[:m0]
            return sol

        def _encode_e31(self, sol, vlb, vub):
            if not getattr(self, "_hide", False):
                return super()._encode(sol, vlb, vub)
            h, z = super()._encode(self._rows_only(sol), vlb, vub)
            # diagnostic: the visible-cut encoding on the identical LP state
            te = time.perf_counter()
            hid_cache = self._struct_cache
            self._lp.augmented_A_b = self._lp_aug_visible; self._struct_cache = None
            try:
                hv, zv = super()._encode(sol, vlb, vub)
            finally:
                self._lp.augmented_A_b = lambda: (self._A, self._b); self._struct_cache = hid_cache
            x = np.asarray(sol["x"]); F = np.flatnonzero(np.abs(x - np.round(x)) > 1e-6)
            rec = dict(cos_z=float(torch.nn.functional.cosine_similarity(z.reshape(1, -1), zv.reshape(1, -1)).item()),
                       cos_h=float(torch.nn.functional.cosine_similarity(h, hv, dim=-1).mean().item()))
            if len(F) >= 2:
                with torch.no_grad():
                    lh = self.model.policy(h[F], z.reshape(1, -1).expand(len(F), -1)).reshape(-1)
                    lv = self.model.policy(hv[F], zv.reshape(1, -1).expand(len(F), -1)).reshape(-1)
                rec.update(agree=int(torch.argmax(lh) == torch.argmax(lv)), dlogit=float((lh - lv).abs().max()))
            dt = time.perf_counter() - te
            rec.update(t_rel=te - self._t0, dt=dt)            # subtracted from the hidden arm's clock in the report
            self._e31.append(rec)
            self._prof["e31_diag"] += dt
            return h, z

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            self._iter_log.append(int(getattr(self._lp, "lp_iters", 0)))
            self._last_obj = float(r.obj) if getattr(r, "feasible", False) else np.nan
            return r

        def _obs(self, sol, vlb, vub):
            """The encoder's dynamic variable inputs (OCOLS), computed as in _encode."""
            sol = self._rows_only(sol)
            st = self._structure()
            b = st["b"]
            x = np.asarray(sol["x"], dtype=np.float64)
            rc = np.asarray(sol["rc"], dtype=np.float64)
            rc_max = max(float(np.abs(rc).max()), 1e-8)
            slack = np.asarray(sol["slack"], dtype=np.float64) - b
            tight = (np.abs(slack) < 1e-4).astype(np.float32)
            vf = st["const_vf"].copy()
            vf[:, 3] = np.asarray(sol["at_lb"], dtype=np.float32)
            vf[:, 4] = np.asarray(sol["at_ub"], dtype=np.float32)
            vf[:, 5] = np.asarray(sol["basis_status"], dtype=np.float32)
            vf[:, 6] = (rc / rc_max).astype(np.float32)
            vf[:, 13] = x.astype(np.float32)
            vf[:, 14] = np.abs(x - np.round(np.clip(x, 0.0, 1.0))).astype(np.float32)
            vf[:, 16] = (tight @ st["A_bin"]) / st["n_rows_f"]
            if float(getattr(self.model.encoder, "bound_features", 0.0)) > 0.5:
                vf[:, 17] = np.asarray(vlb, dtype=np.float32)
                vf[:, 18] = np.asarray(vub, dtype=np.float32)
            return vf[:, OCOLS].astype(np.float32)

        def _encode(self, sol, vlb, vub):
            depth = int((np.asarray(vlb) > 0.5).sum() + (np.asarray(vub) < 0.5).sum())
            if mode in ("hybrid", "full") or depth <= anchor:
                self._nenc += 1
                t0 = time.perf_counter()
                self._last_obs = self._obs(sol, vlb, vub) if mode not in ("hybrid", "full") else None
                t1 = time.perf_counter()
                out = self._encode_e31(sol, vlb, vub)
                self._prof["obs_shallow"] += t1 - t0; self._prof["enc_shallow"] += time.perf_counter() - t1
                return out
            t0 = time.perf_counter()
            self._last_obs = self._obs(sol, vlb, vub)
            t1 = time.perf_counter()
            self._tprop += t1 - t0; self._prof["obs_deep"] += t1 - t0
            st = self._structure()
            out = torch.zeros(st["n"], 128), torch.zeros(1, 128)
            self._prof["zeros_deep"] += time.perf_counter() - t1
            return out

        def _leaf_prob(self, z, depth, n_frac):
            t0 = time.perf_counter()
            r = super()._leaf_prob(z, depth, n_frac)
            self._prof["leafprob"] += time.perf_counter() - t0
            return r

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            if mode in ("hybrid", "full"):
                return super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            self._meta[node.node_id] = dict(par=node.parent_id, var=node.branch_var, dir=node.branch_dir,
                                            depth=int(node.depth), obs=self._last_obs, obj=self._last_obj,
                                            h=h_vars if node.depth <= anchor else None,
                                            z=z if node.depth <= anchor else None)
            if node.depth <= anchor:
                return super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            F = np.asarray(frac_idx, dtype=np.int64)
            t0 = time.perf_counter()
            if inc is None or verify:
                v, lg = self._arm_choice(node, F, logits=True)
            t1 = time.perf_counter()
            if inc is not None:
                vi, lgi = self._inc_choice(node, F)
            t2 = time.perf_counter()
            if verify:
                self._ver.append((int(v == vi), float((lg - lgi).abs().max())))
                self._prof["t_replay"] += t1 - t0; self._prof["t_inc"] += t2 - t1
            elif inc is not None:
                v = vi
            self._tprop += (t2 - t0) if not verify else (t1 - t0); self._nprop += 1
            if dp_backend == "native" and shallow_rerank == "dp":
                # The scorer already emits logits in F order.
                s3e_hold["scores"] = lg.detach().float().reshape(-1).numpy()
            elif rerank_on:               # Stage 1: expose the deep scorer's logits to the top-k reranker
                sc = torch.full((self._structure()["n"],), -float("inf"))
                sc[torch.as_tensor(F)] = (lgi if inc is not None and not verify else lg).detach().float().reshape(-1)
                self._last_policy_scores = sc
            return v, {1.0: None, -1.0: None}

        def _shallow_rerank(self, node, lp, frac_idx, global_ub, default_var):
            # Stage 1 intervenes only below the anchor (A-3's direct-scorer nodes)
            # and only where there is a choice to make.
            if node.depth <= anchor or len(frac_idx) < 2:
                return default_var
            if shallow_rerank.startswith("c2_"):
                return _stage2c_rerank(self, node, lp, frac_idx, global_ub, default_var)
            if shallow_rerank == "dp":
                from tools.dp_policy import rerank as _dp
                return _dp(self, node, lp, frac_idx, default_var, s3e_hold, dp_backend)
            if shallow_rerank.startswith("s3e_"):
                from tools.stage3e_policy import rerank as _s3e
                return _s3e(self, node, lp, frac_idx, default_var, {"s3e_C": "C-rel", "s3e_G": "G-rel"}[shallow_rerank], s3e_hold)
            return super()._shallow_rerank(node, lp, frac_idx, global_ub, default_var)

        def _dyn(self):
            return rdyn if mode == "R" else self.model.dynamics

        def _init_state(self, A):
            m = self._meta[A]
            tk = self._tokens(A) if mode in DYNMODES else None
            return (m["h"], m["z"], tk)

        def _inc_choice(self, node, F):
            j = node.node_id; p = self._meta[j]["par"]
            par_state = self._state.get(p)
            if par_state is None:                      # parent is the anchor (depth == anchor)
                assert self._meta[p]["depth"] == anchor, "missing parent state"
                par_state = self._init_state(p)
            h, zc, tk = par_state
            h = h.float()
            n = h.shape[0]; U = np.arange(n)
            m = self._meta[j]; a_i = int(m["var"])
            with torch.no_grad():
                f = self._feat(j, U)
                t0 = time.perf_counter()
                if mode == "B":
                    prior = h
                elif mode in DYNMODES:
                    a = h[a_i][None]
                    zc, tk = self._dyn().step(zc, a, tk, float(m["dir"]))
                    prior = self._dyn().var_dynamics(h[None], zc, a)[0]
                else:
                    prior = net.T(h, h[a_i][None], m["dir"])
                h = net.ln(prior + net.G(prior, f))
                fi = torch.as_tensor(F)
                anc = j
                while self._meta[anc]["depth"] > anchor:
                    anc = self._meta[anc]["par"]
                lg = self.model.policy(h[fi], self._meta[anc]["z"].expand(len(fi), -1))
                self._prof["inc_infer"] += time.perf_counter() - t0
            hs = h.half() if inc == "fp16" else h
            self._state[j] = (hs, zc, tk); self._kids[j] = 2
            self._live_bytes += hs.element_size() * hs.numel()
            if p in self._kids:                        # free the parent once both children are done
                self._kids[p] -= 1
                if self._kids[p] == 0:
                    ph = self._state.pop(p)[0]; self._kids.pop(p)
                    self._live_bytes -= ph.element_size() * ph.numel()
            self._peak_bytes = max(self._peak_bytes, self._live_bytes)
            self._peak_states = max(self._peak_states, len(self._state))
            return int(F[int(torch.argmax(lg))]), lg

        def _feat(self, j, U):
            t0 = time.perf_counter()
            m, p = self._meta[j], self._meta[self._meta[j]["par"]]
            Oc, Op = m["obs"][U], p["obs"][U]
            oc, op = m["obj"], p["obj"]
            dobj = (oc - op) / max(abs(op), 1.0) if np.isfinite(oc) and np.isfinite(op) else 0.0
            f = np.concatenate([Oc, Oc - Op, (U == m["var"]).astype(np.float32)[:, None],
                                np.full((len(U), 1), m["dir"]), np.full((len(U), 1), 100.0 * dobj)], 1)
            out = (torch.as_tensor(f.astype(np.float32)) - mu) / sd
            self._prof["feat"] += time.perf_counter() - t0
            return out

        def _tokens(self, A):
            if A not in self._tok:
                chain = [A]
                while self._meta[chain[0]]["par"] is not None:
                    chain.insert(0, self._meta[chain[0]]["par"])
                tok = None
                with torch.no_grad():
                    for c in chain[1:]:
                        p = self._meta[self._meta[c]["par"]]
                        _, tok = self._dyn().step(p["z"], p["h"][self._meta[c]["var"]][None], tok,
                                                          float(self._meta[c]["dir"]))
                self._tok[A] = tok
            return self._tok[A]

        def _arm_choice(self, node, F, logits=False):
            t0 = time.perf_counter()
            path = [node.node_id]
            while self._meta[path[0]]["depth"] > anchor:
                path.insert(0, self._meta[path[0]]["par"])
            A, steps = path[0], path[1:]
            acts = np.array([self._meta[j]["var"] for j in steps], dtype=np.int64)
            U = np.unique(np.concatenate([F, acts]))
            pos = {int(v): i for i, v in enumerate(U)}
            fi = torch.as_tensor([pos[int(v)] for v in F])
            hA = self._meta[A]["h"][torch.as_tensor(U)]; zA = self._meta[A]["z"]
            self._prof["path"] += time.perf_counter() - t0
            f0, k0 = self._prof["feat"], self._prof["tokens"]; tt = time.perf_counter()
            with torch.no_grad():
                if mode == "A":
                    f = self._feat(steps[-1], U)
                    v = net.direct(torch.cat([hA[fi], zA.expand(len(fi), -1), f[fi]], -1)).squeeze(-1)
                else:
                    h, zc = hA, zA
                    t1 = time.perf_counter()
                    tk = self._tokens(A) if mode in DYNMODES else None
                    self._prof["tokens"] += time.perf_counter() - t1
                    dyn = self._dyn()
                    for j in steps:
                        f = self._feat(j, U)
                        if mode == "B":
                            prior = h
                        elif mode in DYNMODES:
                            a = h[pos[self._meta[j]["var"]]][None]
                            zc, tk = dyn.step(zc, a, tk, float(self._meta[j]["dir"]))
                            prior = dyn.var_dynamics(h[None], zc, a)[0]
                        else:
                            prior = net.T(h, h[pos[self._meta[j]["var"]]][None], self._meta[j]["dir"])
                        h = net.ln(prior + net.G(prior, f))
                    v = self.model.policy(h[fi], zA.expand(len(fi), -1))
            self._prof["infer"] += time.perf_counter() - tt - (self._prof["feat"] - f0) - (self._prof["tokens"] - k0)
            return (int(F[int(torch.argmax(v))]), v) if logits else int(F[int(torch.argmax(v))])

    nmd = anchor if mode == "hybrid" else 10 ** 6
    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=nmd, cut_mode="none", size_weight=0.0,
                       ctg_weight=0.0, trace_every=1e-9, time_limit=time_limit, node_limit=node_limit,
                       root_dive=root_dive, dive_every=dive_every, dive_time_frac=dive_time_frac,
                       shallow_rerank=shallow_rerank, rerank_k=rerank_k)
    return S(model, torch.device("cpu"), cfg)


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    import resource
    torch.set_num_threads(1)
    tier, seed, arm, node_limit, time_limit = job[:5]
    opts = job[5] if len(job) > 5 else {}          # e.g. {"anchor": 0, "inc": "fp32"}
    A, b, c = instance(tier, seed, 0)
    s = make_solver(load_model(CKPT), arm, node_limit, time_limit, **opts)
    t0, c0 = time.perf_counter(), time.process_time()
    r = s.solve(A, b, c)
    cpu = time.process_time() - c0
    d = r.diagnostics or {}
    it = s._iter_log
    log, seen = [], -1
    for t, n, ub, lb, op in d.get("trace", []):
        if n != seen:
            log.append([n, lb, ub, op, it[n - 1] if 0 < n <= len(it) else 0, t]); seen = n
    return dict(tier=tier, seed=seed, arm=arm, sha=instance_hash(A, b, c), nodes=int(r.n_nodes),
                status=r.status, bound=d.get("global_lb"),
                obj=float(r.objective) if np.isfinite(r.objective) else None,
                wall=time.perf_counter() - t0, encode_time=float(s._timing.get("encode", 0.0)),
                encoder_calls=s._nenc, prop_time=s._tprop, prop_calls=s._nprop,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, log=log,
                cpu=cpu, lp_time=float(s._timing.get("lp", 0.0)), branch_time=float(s._timing.get("branch", 0.0)),
                pc_time=float(s._diag.get("hybrid_pc_time", 0.0)), prof=dict(s._prof),
                peak_state_mb=s._peak_bytes / 2 ** 20, peak_states=s._peak_states, opts=opts,
                dive={k: v for k, v in s._diag.items() if "dive" in k},
                rerank={k: v for k, v in s._diag.items()
                        if k.startswith(("spec_", "rerank_", "lp_count", "lp_iters", "c2_", "s3e_"))},
                e31=getattr(s, "_e31", None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--node_limit", type=int, default=2000)
    ap.add_argument("--time_limit", type=float, default=3600.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["seed"], json.loads(l)["arm"]) for l in open(out)} if out.exists() else set()
    jobs = [(a.tier, s, arm, a.node_limit, a.time_limit) for arm in ["P1", "P4", "P5", "P3", "P2", "P0"]
            if arm in a.arms for s in a.seeds if (s, arm) not in done]
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, jobs):
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r["seed"], r["arm"], r["nodes"], round(r["wall"]), round(r["bound"] or 0, 3), flush=True)


if __name__ == "__main__":
    main()
