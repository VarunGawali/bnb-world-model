"""
Static near-tie / LP-work screen on A-3's own deep-node states (untimed decisions,
timed probes). Pre-registration: results/latent_corr/neartie_preregistration.md.

The A-3 trajectory runs unchanged (probes use an isolated, cleared HiGHS
instance and never touch the main LP, pseudocosts or incumbent). At every
eligible deep node (depth > 3, >= 2 fractional candidates), after A-3 chooses:

  h1  both children of each of A-3's top-5 candidates, warm from the node's
      ACTUAL optimal basis (the basis the real children inherit)  -> gains, iters, seconds
On a systematic sample (every --stab_every-th eligible node):
  h1r repeat of h1 (determinism)
  h2  alternative history: parent re-solved cold in the probe instance, children
      warm from that basis (a degenerate LP can land on another optimal basis)
  h3  children solved cold (no basis)
On every --sb_every-th eligible node: product SB over ALL fractional candidates
(warm, h1) -> A-3's SB regret = 1 - P(A-3) / max P.
Also records, for the chosen variable, whether / when each real child is
processed and the iterations its real LP needed.

python tools/neartie_screen.py --seeds 750100 ... --out results/latent_corr/neartie_medium.jsonl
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
import torch

TOPK = 5
MIN_DEPTH = 4            # A-3: fresh v3 at depth <= 3, direct scorer below


def make_screen(model, node_limit, stab_every, sb_every):
    from tools.latent_prop_solver import make_solver
    base = make_solver(model, "P2", node_limit, 1e6, anchor=3)
    S = type(base)

    class Screen(S):
        def _lp_init(self):
            super()._lp_init()
            self._rows, self._pending, self._elig = [], None, 0
            self._proc, self._nproc = {}, 0     # node_id -> (order, real iters, real seconds)
            self._last = (0, 0.0)

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            i0, t0 = getattr(self._lp, "lp_iters", 0), time.perf_counter()
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            self._last = (int(getattr(self._lp, "lp_iters", 0) - i0), time.perf_counter() - t0)
            return r

        def _pc_observe(self, node, child_obj):
            self._nproc += 1
            self._proc[int(node.node_id)] = (self._nproc, self._last[0], self._last[1])
            return super()._pc_observe(node, child_obj)

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            v, toks = super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            F = np.asarray(frac_idx, dtype=np.int64)
            if node.depth >= MIN_DEPTH and len(F) >= 2:
                _, lg = self._arm_choice(node, F, logits=True)
                lg = lg.detach().numpy().astype(float)
                order = F[np.argsort(-lg, kind="stable")]
                assert int(order[0]) == int(v), "A-3 replay must reproduce the solver's choice"
                self._pending = (int(node.node_id), order[:TOPK].tolist(), F.tolist())
            else:
                self._pending = None
            return v, toks

        def _probe(self, node, j, basis, ub, v0):
            cap = max(ub - v0, 1e-6) if np.isfinite(ub) else 1e6
            out = []
            for up in (True, False):
                lb, ubv = node.var_lb.copy(), node.var_ub.copy()
                if up:
                    lb[j] = 1.0
                else:
                    ubv[j] = 0.0
                lpb = getattr(self, "_spec_backend", None)
                i0 = getattr(lpb, "lp_iters", 0) if lpb is not None else 0
                t0 = time.perf_counter()
                r, st = self._spec_lp(lb, ubv, basis)
                dt = time.perf_counter() - t0
                it = int(getattr(self._spec_backend, "lp_iters", 0) - i0)
                g = cap if st == "infeasible" else (min(max(r.obj - v0, 1e-6), cap) if st == "ok" else None)
                out.append([g, it, dt, st])
            return out          # [[gain, iters, secs, status] up, [...] down]

        def _push_children(self, heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id):
            if self._pending is not None and self._pending[0] == int(node.node_id):
                nid, top, F = self._pending
                self._elig += 1
                e = self._elig
                v0 = float(lp.obj)
                row = dict(node=nid, depth=int(node.depth), nF=len(F), choice=int(branch_var), top=top,
                           ub=float(global_ub) if np.isfinite(global_ub) else None, v0=v0, n_at=self._nproc,
                           h1={str(j): self._probe(node, j, lp.basis, global_ub, v0) for j in top})
                if e % stab_every == 0:
                    row["h1r"] = {str(j): self._probe(node, j, lp.basis, global_ub, v0) for j in top}
                    r0, st0 = self._spec_lp(node.var_lb, node.var_ub, None)
                    row["h2_parent"] = st0
                    if st0 == "ok":
                        row["h2"] = {str(j): self._probe(node, j, r0.basis, global_ub, v0) for j in top}
                    row["h3"] = {str(j): self._probe(node, j, None, global_ub, v0) for j in top}
                if e % sb_every == 0:
                    row["sb_all"] = {str(j): self._probe(node, j, lp.basis, global_ub, v0) for j in F}
                row["kids"] = [next_id, next_id + 1]     # ids the real children receive (if pushed)
                self._rows.append(row)
                self._pending = None
            return super()._push_children(heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id)

    cfg = base.cfg
    return Screen(model, torch.device("cpu"), cfg)


def _job(args):
    seed, node_limit, stab_every, sb_every, check = args
    from bnb_wm.threads import torch_threads, runtime_info, check as tcheck
    torch_threads(1)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT, make_solver
    from tools.run_benchmark import instance, instance_hash
    A, b, c = instance("medium", seed, 0)
    s = make_screen(load_model(CKPT), node_limit, stab_every, sb_every)
    t0 = time.perf_counter(); r = s.solve(A, b, c); wall = time.perf_counter() - t0
    d = r.diagnostics or {}
    out = dict(seed=seed, sha=instance_hash(A, b, c), nodes=int(r.n_nodes), bound=d.get("global_lb"),
               obj=float(r.objective) if np.isfinite(r.objective) else None, wall=wall,
               main_iters=int(getattr(s._lp, "lp_iters", 0)), main_lp_time=float(s._timing.get("lp", 0.0)),
               rows=s._rows, proc={str(k): v for k, v in s._proc.items()}, n_elig=s._elig)
    if check:     # the probes must not change the trajectory: compare with plain A-3
        p = make_solver(load_model(CKPT), "P2", node_limit, 1e6, anchor=3)
        rp = p.solve(A, b, c)
        out["check"] = dict(nodes=int(rp.n_nodes), bound=(rp.diagnostics or {}).get("global_lb"),
                            main_iters=int(getattr(p._lp, "lp_iters", 0)))
    ti = runtime_info()
    out.update(threads=ti, thread_violations=tcheck(ti), load1=_os.getloadavg()[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=2000)
    ap.add_argument("--stab_every", type=int, default=10)
    ap.add_argument("--sb_every", type=int, default=20)
    ap.add_argument("--check_first", action="store_true", help="verify trajectory equivalence on the first seed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in open(out)} if out.exists() else set()
    ctx = get_context("spawn")
    for i, s in enumerate(a.seeds):
        if s in done:
            continue
        with ctx.Pool(1) as pool:
            r = pool.apply(_job, ((s, a.node_limit, a.stab_every, a.sb_every, a.check_first and i == 0),))
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(s, r["nodes"], r["n_elig"], f"{r['wall']:.0f}s", r.get("check"), r["bound"],
              f"viol={r['thread_violations']}", flush=True)


if __name__ == "__main__":
    main()
