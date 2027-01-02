"""
Stage 2A/2B static screen (results/latent_corr/stage2_preregistration.md).

A-3 runs unchanged (all probes use the isolated, cleared probe HiGHS instance;
no incumbent, pseudocost or main-LP state is touched). At every --every-th
eligible deep node (depth > 3, >= 3 fractional candidates), up to --max_nodes
per instance, we record for the parent P (value v0, incumbent U, basis B):

  par_sb    exact gains (up, down) of EVERY fractional candidate at P
  top       A-3's top-5 (A-3 order); the shortlist is top[:3]
  tab3      one-row tableau estimates (up, down) for the shortlist  + seconds
  tab_all   tableau estimates for every fractional candidate          + seconds
  kids      for each shortlist candidate a and direction (up, down):
              the child LP (value, status); if open:
              a3      A-3's order of the child's candidates (scored on the real
                      child LP: the oracle ceiling for a refreshed proposal)
              a3_s    seconds of that scoring call
              sb      exact gains (up, down) of EVERY fractional candidate at the
                      child, warm from the child's basis (full child SB)
Gains are LP objective increases; an infeasible child gets the cap U - v0 (1e6
without an incumbent), exactly as in tools/neartie_screen.py.

python tools/stage2_screen.py --seeds 750470 750471 750472 750473 \
    --out results/latent_corr/stage2_medium.jsonl --check_first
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

MIN_DEPTH = 4            # A-3: fresh v3 at depth <= 3, direct scorer below
SHORT = 3


def make_screen(model, node_limit, every, max_nodes):
    from tools.latent_prop_solver import make_solver
    base = make_solver(model, "P2", node_limit, 1e6, anchor=3)
    S = type(base)

    class Fake:
        def __init__(self, nid):
            self.node_id = nid

    class Screen(S):
        def _lp_init(self):
            super()._lp_init()
            self._rows, self._pending, self._elig, self._hid = [], None, 0, -1

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            v, toks = super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            F = np.asarray(frac_idx, dtype=np.int64)
            self._pending = None
            if node.depth >= MIN_DEPTH and len(F) >= SHORT:
                self._elig += 1
                if self._elig % every == 0 and len(self._rows) < max_nodes:
                    _, lg = self._arm_choice(node, F, logits=True)
                    order = F[np.argsort(-lg.detach().numpy().astype(float), kind="stable")]
                    assert int(order[0]) == int(v), "A-3 replay must reproduce the solver's choice"
                    self._pending = (int(node.node_id), order[:5].tolist(), F.tolist())
            return v, toks

        # ---- probes -------------------------------------------------------
        def _gain(self, r, st, v0, cap):
            if st == "infeasible":
                return cap
            if st != "ok":
                return None
            return min(max(float(r.obj) - v0, 0.0), cap)

        def _sb_all(self, lb0, ub0, basis, cands, v0, cap):
            out = {}
            for j in cands:
                g = []
                for up in (True, False):
                    lb, ub = lb0.copy(), ub0.copy()
                    if up:
                        lb[j] = 1.0
                    else:
                        ub[j] = 0.0
                    r, st = self._spec_lp(lb, ub, basis)
                    g.append(self._gain(r, st, v0, cap))
                out[str(int(j))] = g
            return out

        def _a3_child(self, parent, j, d, r, lb, ub, Fc):
            """A-3's order of the child's candidates, from the real child LP."""
            hid = self._hid; self._hid -= 1
            self._meta[hid] = dict(par=int(parent.node_id), var=int(j), dir=d, depth=int(parent.depth) + 1,
                                   obs=self._obs(r.sol, lb, ub), obj=float(r.obj), h=None, z=None)
            try:
                t0 = time.perf_counter()
                _, lg = self._arm_choice(Fake(hid), Fc, logits=True)
                dt = time.perf_counter() - t0
            finally:
                del self._meta[hid]
            order = Fc[np.argsort(-lg.detach().numpy().astype(float), kind="stable")]
            return order[:5].tolist(), dt

        def _push_children(self, heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id):
            if self._pending is not None and self._pending[0] == int(node.node_id):
                nid, top, F = self._pending
                self._pending = None
                T0 = time.perf_counter()
                v0 = float(lp.obj)
                U = float(global_ub) if np.isfinite(global_ub) else None
                cap = max(U - v0, 1e-6) if U is not None else 1e6
                short = top[:SHORT]
                row = dict(node=nid, depth=int(node.depth), nF=len(F), top=top, v0=v0, ub=U, cap=cap,
                           elig=self._elig)
                for key, cands in (("tab3", short), ("tab_all", F)):
                    t0 = time.perf_counter()
                    g = self._tableau_gains(lp, cands, node, cap)
                    row[key] = None if g is None else [[min(a, cap), min(b, cap)] for a, b in g]
                    row[key + "_s"] = time.perf_counter() - t0
                row["par_sb"] = self._sb_all(node.var_lb, node.var_ub, lp.basis, F, v0, cap)
                kids = {}
                for j in short:
                    for up, d in ((True, 1.0), (False, -1.0)):
                        lb, ub = node.var_lb.copy(), node.var_ub.copy()
                        if up:
                            lb[j] = 1.0
                        else:
                            ub[j] = 0.0
                        r, st = self._spec_lp(lb, ub, lp.basis)
                        k = dict(status=st, obj=float(r.obj) if st == "ok" else None)
                        if st == "ok":
                            fr = np.abs(r.x - np.round(r.x)); fr[lb == ub] = 0
                            Fc = np.flatnonzero(fr > 1e-6).astype(np.int64)
                            k["closed"] = bool(len(Fc) == 0 or (U is not None and r.obj >= U - 1e-9))
                            if not k["closed"]:
                                k["nF"] = int(len(Fc))
                                if len(Fc) >= 2:
                                    k["a3"], k["a3_s"] = self._a3_child(node, j, d, r, lb, ub, Fc)
                                else:
                                    k["a3"], k["a3_s"] = Fc.tolist(), 0.0
                                k["sb"] = self._sb_all(lb, ub, r.basis, Fc, v0, cap)
                        kids[f"{j}:{'u' if up else 'd'}"] = k
                row["kids"] = kids
                row["secs"] = time.perf_counter() - T0
                self._rows.append(row)
            return super()._push_children(heap, node, branch_var, lp, global_ub, z, h_vars, child_tokens, next_id)

    return Screen(model, torch.device("cpu"), base.cfg)


def _job(args):
    seed, node_limit, every, max_nodes, check = args
    from bnb_wm.threads import torch_threads, runtime_info, check as tcheck
    torch_threads(1)
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT, make_solver
    from tools.run_benchmark import instance, instance_hash
    A, b, c = instance("medium", seed, 0)
    s = make_screen(load_model(CKPT), node_limit, every, max_nodes)
    t0 = time.perf_counter(); r = s.solve(A, b, c); wall = time.perf_counter() - t0
    d = r.diagnostics or {}
    out = dict(seed=seed, sha=instance_hash(A, b, c), nodes=int(r.n_nodes), bound=d.get("global_lb"),
               obj=float(r.objective) if np.isfinite(r.objective) else None, wall=wall,
               main_iters=int(getattr(s._lp, "lp_iters", 0)), rows=s._rows, n_elig=s._elig,
               spec={k: v for k, v in d.items() if k.startswith("spec_")},
               basis_mode=_os.environ.get("BNB_BASIS_MODE", "parent"))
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
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--max_nodes", type=int, default=32)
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
            r = pool.apply(_job, ((s, a.node_limit, a.every, a.max_nodes, a.check_first and i == 0),))
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(s, r["nodes"], r["n_elig"], len(r["rows"]), f"{r['wall']:.0f}s", r.get("check"), r["bound"],
              f"viol={r['thread_violations']}", flush=True)


if __name__ == "__main__":
    main()
