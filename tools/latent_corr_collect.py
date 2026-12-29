"""
CPU test 4 (latent correction) — trajectory collection. No training here.

Runs full v3 (fresh encoder at every node, best-bound, hybrid with
neural_max_depth = inf) for --node_limit nodes and saves, per processed node:
  node id, parent id, depth, branch var / direction from the parent,
  raw LP objective, fresh variable embeddings h (fp16, all rows), fresh z,
  the encoder's exact input features (variables 19 cols, constraints 5 cols),
  the fractional candidate set, the solver's choice, and the one-step
  dynamics prior (lazy rows of the candidate set + predicted z) from the
  parent's fresh state.
Full rows and features allow later k-step replay with corrected states.

Output: checkpoints/latent_corr/<tier>_<seed>.npz (gitignored) + a manifest
line in --manifest with the instance hash.

python tools/latent_corr_collect.py --seeds 1300 ... --manifest results/latent_corr/manifest.jsonl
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
OUT_DIR = Path("checkpoints/latent_corr")


def make_solver(model, node_limit):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver

    class Collect(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            self._mem, self._rec, self._x_in = {}, [], None
            self._hook = self.model.encoder.register_forward_pre_hook(self._grab)

        def _grab(self, mod, args, kwargs=None):
            self._x_in = args[0].detach().clone()

        def _lp_solve(self, vlb, vub, warm_basis, time_limit=1e30):
            r = super()._lp_solve(vlb, vub, warm_basis, time_limit=time_limit)
            self._last_obj = float(r.obj) if getattr(r, "feasible", False) else np.nan
            return r

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            bv, toks = super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            n = h_vars.size(0)
            par = self._mem.get(node.parent_id) if node.parent_id is not None else None
            F = np.asarray(frac_idx, dtype=np.int64)
            with torch.no_grad():
                if par is None:
                    tok = None
                else:
                    _, tok = self.model.dynamics.step(par["z"], par["h"][node.branch_var].unsqueeze(0),
                                                      par["tok"], float(node.branch_dir))
                lf = self.model.policy(h_vars[torch.as_tensor(F)], z.expand(len(F), -1)).numpy()
                assert int(F[int(np.argmax(lf))]) == int(bv)
                dyn_rows, dyn_z = None, None
                if par is not None:
                    m = self.model.dynamics
                    U = np.unique(np.append(F, node.branch_var))
                    pos = {int(v): i for i, v in enumerate(U)}
                    hU = par["h"][torch.as_tensor(U)].unsqueeze(0)
                    a = hU[:, pos[int(node.branch_var)]]
                    dyn_z, _ = m.step(par["z"], a, par["tok"], float(node.branch_dir))
                    hU = m.var_dynamics(hU, dyn_z, a)[0]
                    dyn_rows = hU[torch.as_tensor([pos[int(v)] for v in F])].numpy().astype(np.float16)
                    dyn_z = dyn_z.numpy()[0]
            self._mem[node.node_id] = dict(h=h_vars.detach().clone(), z=z.detach().clone(), tok=tok)
            xin = self._x_in.numpy()
            self._rec.append(dict(
                node=int(node.node_id), parent=-1 if node.parent_id is None else int(node.parent_id),
                depth=int(node.depth), var=-1 if node.branch_var is None else int(node.branch_var),
                dir=0.0 if node.branch_dir is None else float(node.branch_dir),
                obj=self._last_obj, choice=int(bv), F=F,
                h=h_vars.numpy().astype(np.float16), z=z.numpy()[0],
                xv=xin[:n].astype(np.float32), xc=xin[n:, :5].astype(np.float32),
                dyn_rows=dyn_rows, dyn_z=dyn_z))
            return bv, toks

    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=10 ** 6, cut_mode="none",
                       size_weight=0.0, ctg_weight=0.0, time_limit=7200.0, node_limit=node_limit)
    return Collect(model, torch.device("cpu"), cfg)


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    torch.set_num_threads(1)
    tier, seed, node_limit = job
    A, b, c = instance(tier, seed, 0)
    s = make_solver(load_model(CKPT), node_limit)
    t0 = time.perf_counter()
    r = s.solve(A, b, c)
    R = s._rec
    N = len(R)
    Fl = np.array([len(x["F"]) for x in R], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(Fl)])
    has = np.array([x["dyn_rows"] is not None for x in R])
    H = R[0]["h"].shape[1]
    dyn_rows = np.zeros((off[-1], H), dtype=np.float16)
    dyn_z = np.zeros((N, H), dtype=np.float32)
    for i, x in enumerate(R):
        if x["dyn_rows"] is not None:
            dyn_rows[off[i]:off[i + 1]] = x["dyn_rows"]; dyn_z[i] = x["dyn_z"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{tier}_{seed}.npz"
    np.savez(path,
             node=np.array([x["node"] for x in R]), parent=np.array([x["parent"] for x in R]),
             depth=np.array([x["depth"] for x in R]), var=np.array([x["var"] for x in R]),
             dir=np.array([x["dir"] for x in R]), obj=np.array([x["obj"] for x in R]),
             choice=np.array([x["choice"] for x in R]),
             F=np.concatenate([x["F"] for x in R]), F_off=off,
             h=np.stack([x["h"] for x in R]), z=np.stack([x["z"] for x in R]),
             xv=np.stack([x["xv"] for x in R]), xc=np.stack([x["xc"] for x in R]),
             dyn_rows=dyn_rows, dyn_z=dyn_z, has_parent=has)
    return dict(tier=tier, seed=seed, sha=instance_hash(A, b, c), nodes=int(r.n_nodes), records=N,
                file=str(path), wall=time.perf_counter() - t0, bound=(r.diagnostics or {}).get("global_lb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    man = Path(a.manifest); man.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in open(man)} if man.exists() else set()
    jobs = [(a.tier, s, a.node_limit) for s in a.seeds if s not in done]
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, jobs):
            with open(man, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r["seed"], r["records"], round(r["wall"]), flush=True)


if __name__ == "__main__":
    main()
