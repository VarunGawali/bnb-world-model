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
import argparse, json, pickle, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from tools.latent_corr_fit import OCOLS
from tools.latent_corr_stageB import HEADS, ArmNet

CKPT = "checkpoints/v3/joint/phase4_best.pt"
ARMS = {"P0": "hybrid", "P1": "full", "P2": "A", "P3": "B", "P4": "C", "P5": "D"}
ANCHOR = 6
HEAD_SEED = 0


def make_solver(model, arm, node_limit, time_limit):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    mode = ARMS[arm]
    stats = pickle.load(open(HEADS / "stats.pkl", "rb"))
    mu, sd = torch.as_tensor(stats["mu"]), torch.as_tensor(stats["sd"])
    net = None
    if mode in ("A", "B", "C", "D"):
        chosen = json.load(open(HEADS / "chosen.json"))
        net = ArmNet(mode, 128, len(stats["mu"]), stats, HEAD_SEED)
        net.load_state_dict(torch.load(HEADS / f"{mode}_{HEAD_SEED}_{chosen[mode]}.pt")); net.eval()

    class S(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            self._iter_log, self._meta = [], {}
            self._last_obs = None
            self._tprop, self._nprop, self._nenc = 0.0, 0, 0
            self._tok = {}

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            self._iter_log.append(int(getattr(self._lp, "lp_iters", 0)))
            self._last_obj = float(r.obj) if getattr(r, "feasible", False) else np.nan
            return r

        def _obs(self, sol, vlb, vub):
            """The encoder's dynamic variable inputs (OCOLS), computed as in _encode."""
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
            if mode in ("hybrid", "full") or depth <= ANCHOR:
                self._nenc += 1
                self._last_obs = self._obs(sol, vlb, vub) if mode not in ("hybrid", "full") else None
                return super()._encode(sol, vlb, vub)
            t0 = time.perf_counter()
            self._last_obs = self._obs(sol, vlb, vub)
            self._tprop += time.perf_counter() - t0
            st = self._structure()
            return torch.zeros(st["n"], 128), torch.zeros(1, 128)

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            if mode in ("hybrid", "full"):
                return super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            self._meta[node.node_id] = dict(par=node.parent_id, var=node.branch_var, dir=node.branch_dir,
                                            depth=int(node.depth), obs=self._last_obs, obj=self._last_obj,
                                            h=h_vars if node.depth <= ANCHOR else None,
                                            z=z if node.depth <= ANCHOR else None)
            if node.depth <= ANCHOR:
                return super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            t0 = time.perf_counter()
            v = self._arm_choice(node, np.asarray(frac_idx, dtype=np.int64))
            self._tprop += time.perf_counter() - t0; self._nprop += 1
            return v, {1.0: None, -1.0: None}

        def _feat(self, j, U):
            m, p = self._meta[j], self._meta[self._meta[j]["par"]]
            Oc, Op = m["obs"][U], p["obs"][U]
            oc, op = m["obj"], p["obj"]
            dobj = (oc - op) / max(abs(op), 1.0) if np.isfinite(oc) and np.isfinite(op) else 0.0
            f = np.concatenate([Oc, Oc - Op, (U == m["var"]).astype(np.float32)[:, None],
                                np.full((len(U), 1), m["dir"]), np.full((len(U), 1), 100.0 * dobj)], 1)
            return (torch.as_tensor(f.astype(np.float32)) - mu) / sd

        def _tokens(self, A):
            if A not in self._tok:
                chain = [A]
                while self._meta[chain[0]]["par"] is not None:
                    chain.insert(0, self._meta[chain[0]]["par"])
                tok = None
                with torch.no_grad():
                    for c in chain[1:]:
                        p = self._meta[self._meta[c]["par"]]
                        _, tok = self.model.dynamics.step(p["z"], p["h"][self._meta[c]["var"]][None], tok,
                                                          float(self._meta[c]["dir"]))
                self._tok[A] = tok
            return self._tok[A]

        def _arm_choice(self, node, F):
            path = [node.node_id]
            while self._meta[path[0]]["depth"] > ANCHOR:
                path.insert(0, self._meta[path[0]]["par"])
            A, steps = path[0], path[1:]
            acts = np.array([self._meta[j]["var"] for j in steps], dtype=np.int64)
            U = np.unique(np.concatenate([F, acts]))
            pos = {int(v): i for i, v in enumerate(U)}
            fi = torch.as_tensor([pos[int(v)] for v in F])
            hA = self._meta[A]["h"][torch.as_tensor(U)]; zA = self._meta[A]["z"]
            with torch.no_grad():
                if mode == "A":
                    f = self._feat(steps[-1], U)
                    v = net.direct(torch.cat([hA[fi], zA.expand(len(fi), -1), f[fi]], -1)).squeeze(-1)
                else:
                    h, zc = hA, zA
                    tk = self._tokens(A) if mode == "C" else None
                    dyn = self.model.dynamics
                    for j in steps:
                        f = self._feat(j, U)
                        if mode == "B":
                            prior = h
                        elif mode == "C":
                            a = h[pos[self._meta[j]["var"]]][None]
                            zc, tk = dyn.step(zc, a, tk, float(self._meta[j]["dir"]))
                            prior = dyn.var_dynamics(h[None], zc, a)[0]
                        else:
                            prior = net.T(h, h[pos[self._meta[j]["var"]]][None], self._meta[j]["dir"])
                        h = net.ln(prior + net.G(prior, f))
                    v = self.model.policy(h[fi], zA.expand(len(fi), -1))
            return int(F[int(torch.argmax(v))])

    nmd = 6 if mode == "hybrid" else 10 ** 6
    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=nmd, cut_mode="none", size_weight=0.0,
                       ctg_weight=0.0, trace_every=1e-9, time_limit=time_limit, node_limit=node_limit)
    return S(model, torch.device("cpu"), cfg)


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    import resource
    torch.set_num_threads(1)
    tier, seed, arm, node_limit, time_limit = job
    A, b, c = instance(tier, seed, 0)
    s = make_solver(load_model(CKPT), arm, node_limit, time_limit)
    t0 = time.perf_counter()
    r = s.solve(A, b, c)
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
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, log=log)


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
