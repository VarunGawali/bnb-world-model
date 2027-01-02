"""
CPU test 3, Phase A — offline latent-propagation diagnostic.

Reference trajectory: full v3 (fresh encoder at every node, hybrid with
neural_max_depth = inf, best-bound). At every processed node of depth > 6
whose ancestor at ancestral distance k exists (k in 1, 2, 4, 8, 16), score the
node's exact fractional candidates with v3's policy head on:

  fresh  real encoder output at the node                      (reference)
  copy   real (h, z) of the ancestor at distance k
  dynz   ancestor's h, dynamics-predicted z (chain of k steps)
  dyn    dynamics-predicted (h, z): k chained steps from the ancestor, actions
         = the real branching variables/directions on the path
  noise  ancestor's (h, z) plus a random residual with the same per-row norm as
         dyn's change (matched-magnitude perturbation)
  pc0    the solver's own PC-0 choice at the node (k-independent)

All arms see the same exact information: the node's true fractional set.
The policy head and _VarDynamics are per-variable given z, so predictions are
computed only for the needed rows (candidates + path actions); this is exact
(checked once per run against a full-V step).

Sampled nodes (deterministic 1 in --sb_every by node id) also get exact
product strong branching on every candidate (isolated speculative LPs; gains
of closed children = incumbent - parent bound), giving SB regret per arm.

The trajectory is never changed by the diagnostic (probes run on the
separate speculative backend; fresh's top-1 must equal the solver's choice).

python tools/latent_prop_offline.py --seeds 750050 ... --out results/latent_prop/offline_medium.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit  # before numpy/torch: BLAS pools size at load
if __name__ == "__main__":  # only as an entry point; importing this module changes nothing
    _threads_limit()
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

CKPT = "checkpoints/v3/joint/phase4_best.pt"
KS = (1, 2, 4, 8, 16)
MIN_DEPTH = 7


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def make_solver(model, node_limit, sb_every, rng_seed):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver

    class Diag(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            self._mem = {}      # node_id -> dict(h, z, tok, parent, var, dir, depth)
            self._rows = []
            self._rng = np.random.default_rng(rng_seed)
            self._checked = False
            self._tm = {"lazy": [], "full_step": [], "encode": []}

        def _encode(self, sol, vlb, vub):
            t = time.perf_counter()
            r = super()._encode(sol, vlb, vub)
            self._tm["encode"].append(time.perf_counter() - t)
            return r

        # ------------------------------------------------------------------
        def _scores(self, h_rows, z):
            with torch.no_grad():
                return self.model.policy(h_rows, z.expand(h_rows.size(0), -1)).numpy()

        def _chain(self, path, F):
            """path = [A_k, ..., A_1, node] (mem dicts; node may be partial).
            Returns predicted (h rows for F, z) and dynz z."""
            m = self.model.dynamics
            acts = [p["var"] for p in path[1:]]
            U = np.unique(np.concatenate([F, np.asarray(acts, dtype=np.int64)]))
            pos = {int(v): i for i, v in enumerate(U)}
            A0 = path[0]
            h = A0["h"][torch.as_tensor(U)].unsqueeze(0)
            z, tok = A0["z"], A0["tok"]
            with torch.no_grad():
                for p in path[1:]:
                    a = h[:, pos[int(p["var"])]]
                    z_next, tok = m.step(z, a, tok, float(p["dir"]))
                    h = m.var_dynamics(h, z_next, a)
                    z = z_next
            idx = torch.as_tensor([pos[int(v)] for v in F])
            return h[0, idx], z

        def _check_lazy(self, A, child_var, child_dir, F):
            """Full-V step_full vs lazy rows (exactness check, once)."""
            with torch.no_grad():
                a = A["h"][child_var].unsqueeze(0)
                t = time.perf_counter()
                _, hf, _ = self.model.dynamics_step_full(A["z"], a, A["h"], A["tok"], float(child_dir))
                self._tm["full_step"].append(time.perf_counter() - t)
            hl, _ = self._chain([A, {"var": child_var, "dir": child_dir}], F)
            return float((hf[torch.as_tensor(F)] - hl).abs().max())

        def _sb(self, node, frac_idx, ub):
            r0, st0 = self._spec_lp(node.var_lb, node.var_ub, None)
            if st0 != "ok":
                return None
            v0 = r0.obj
            cap = max(ub - v0, 1e-6) if np.isfinite(ub) else 1e6
            out = {}
            for j in frac_idx:
                g = []
                for up in (True, False):
                    lb, ubv = node.var_lb.copy(), node.var_ub.copy()
                    if up:
                        lb[j] = 1.0
                    else:
                        ubv[j] = 0.0
                    r, st = self._spec_lp(lb, ubv, r0.basis)
                    if st == "infeasible":
                        g.append(cap)
                    elif st == "ok":
                        g.append(min(max(r.obj - v0, 1e-6), cap))
                    else:
                        g.append(np.nan)
                if not np.isnan(g).any():
                    out[int(j)] = g[0] * g[1]
            return out

        # ------------------------------------------------------------------
        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            bv, toks = super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            par = self._mem.get(node.parent_id) if node.parent_id is not None else None
            # real token history at this node = parent's history + token(parent -> node)
            if par is None:
                tok = None
            else:
                with torch.no_grad():
                    _, tok = self.model.dynamics.step(par["z"], par["h"][node.branch_var].unsqueeze(0),
                                                      par["tok"], float(node.branch_dir))
            me = dict(h=h_vars.detach().clone(), z=z.detach().clone(), tok=tok, parent=node.parent_id,
                      var=node.branch_var, dir=node.branch_dir, depth=int(node.depth))
            self._mem[node.node_id] = me
            if node.depth < MIN_DEPTH:
                return bv, toks

            F = np.asarray(frac_idx, dtype=np.int64)
            fresh = self._scores(h_vars[torch.as_tensor(F)], z)
            assert int(F[int(np.argmax(fresh))]) == int(bv), "fresh arm must reproduce the solver's choice"
            pc = int(F[int(np.argmax(self._pc.scores(F, x)))])
            ub = getattr(self, "_cur_ub", np.inf)
            row = dict(node=int(node.node_id), depth=int(node.depth), nF=int(len(F)), fresh=int(bv), pc0=pc, k={})
            top5 = set(F[np.argsort(-fresh)[:5]].tolist())

            path = [me]
            cur = me
            for k in range(1, max(KS) + 1):
                if cur["parent"] is None or cur["parent"] not in self._mem:
                    break
                cur = self._mem[cur["parent"]]
                path.insert(0, cur)
                if k not in KS:
                    continue
                A = path[0]
                if not self._checked:
                    err = self._check_lazy(A, path[1]["var"], path[1]["dir"], F)
                    assert err < 1e-4, f"lazy rows differ from full step ({err})"
                    self._checked = True
                Ft = torch.as_tensor(F)
                hc, zc = A["h"][Ft], A["z"]
                t = time.perf_counter()
                hd, zd = self._chain(path[:-1] + [{"var": me["var"], "dir": me["dir"]}], F)
                self._tm["lazy"].append((k, time.perf_counter() - t))
                # matched-magnitude random residual (per row for h; whole vector for z)
                dh = (hd - hc).norm(dim=-1, keepdim=True)
                eh = torch.as_tensor(self._rng.standard_normal(hc.shape), dtype=hc.dtype)
                hn = hc + eh / eh.norm(dim=-1, keepdim=True).clamp_min(1e-12) * dh
                ez = torch.as_tensor(self._rng.standard_normal(zc.shape), dtype=zc.dtype)
                zn = zc + ez / ez.norm().clamp_min(1e-12) * (zd - zc).norm()
                hf = h_vars[Ft]
                arms = {"copy": (hc, zc), "dynz": (hc, zd), "dyn": (hd, zd), "noise": (hn, zn)}
                res = {}
                for name, (hh, zz) in arms.items():
                    s = self._scores(hh, zz)
                    ch = int(F[int(np.argmax(s))])
                    res[name] = dict(
                        ch=ch, top1=int(ch == bv),
                        top5=len(top5 & set(F[np.argsort(-s)[:5]].tolist())) / min(5, len(F)),
                        rho=_spearman(s, fresh),
                        cos_h=float(torch.nn.functional.cosine_similarity(hh, hf, dim=-1).mean()),
                        cos_z=float(torch.nn.functional.cosine_similarity(zz, z, dim=-1).mean()))
                row["k"][k] = res
            if (node.node_id * 2654435761) % self._sb_every == 0:
                sb = self._sb(node, F, ub)
                if sb:
                    row["sb"] = sb
            self._rows.append(row)
            return bv, toks

    class Tracked(Diag):
        def _push_children(self, heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id):
            self._cur_ub = global_ub
            return super()._push_children(heap, node, branch_var, lp, global_ub, z, h_vars,
                                          child_tokens, next_id)

    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=10 ** 6, cut_mode="none",
                       size_weight=0.0, ctg_weight=0.0, time_limit=7200.0, node_limit=node_limit)
    s = Tracked(model, torch.device("cpu"), cfg)
    s._sb_every = sb_every
    return s


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    torch.set_num_threads(1)
    tier, seed, node_limit, sb_every = job
    A, b, c = instance(tier, seed, 0)
    m = load_model(CKPT)
    s = make_solver(m, node_limit, sb_every, seed)
    t0 = time.perf_counter()
    r = s.solve(A, b, c)
    d = r.diagnostics or {}
    lazy = {}
    for k, t in s._tm["lazy"]:
        lazy.setdefault(k, []).append(t)
    return dict(tier=tier, seed=seed, sha=instance_hash(A, b, c), nodes=int(r.n_nodes),
                bound=d.get("global_lb"), wall=time.perf_counter() - t0,
                t_encode=float(np.mean(s._tm["encode"])), t_full_step=float(np.mean(s._tm["full_step"])) if s._tm["full_step"] else None,
                t_lazy={k: float(np.mean(v)) for k, v in lazy.items()},
                h_bytes=int(1000 * 128 * 4), rows=s._rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=1000)
    ap.add_argument("--sb_every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["seed"] for l in open(out)}
    jobs = [(a.tier, s, a.node_limit, a.sb_every) for s in a.seeds if s not in done]
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, jobs):
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r["seed"], r["nodes"], len(r["rows"]), round(r["wall"]), flush=True)


if __name__ == "__main__":
    main()
