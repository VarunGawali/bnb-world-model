"""
CPU test 3, Phase A supplementary diagnostics (NOT part of the pre-registered gate).

Replays the same deterministic full-v3 trajectory as tools/latent_prop_offline.py
(same instances, same node limit; fresh's choice is asserted equal to the
solver's), without SB probes, and records at every node with a parent:

  - fresh policy logits on the exact candidate set: top-2 margin (raw and
    divided by the logit std over candidates)
  - for each ancestral distance k in (1, 2, 4, 8, 16):
      copy   (h_anc, z_anc)        dyn    (h_pred, z_pred)
      dynz   (h_anc, z_pred)       hRzP   (h_fresh, z_pred)
      hPzR   (h_pred, z_fresh)     noise  (h_anc + matched residual, z_anc + matched residual)
    each with: choice, top-1 agreement, centred policy-logit MSE vs fresh,
    h MSE / cosine on candidate rows, z MSE / cosine
  - the tree: node id, parent id, depth, processing order (for refresh-cost
    simulation)
SB regret for these arms is obtained by joining node ids with the Phase A
file (whose SB scores cover every candidate at sampled nodes).

python tools/latent_prop_supp.py --seeds 750051 ... --out results/latent_prop/supp_medium.jsonl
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


def make_solver(model, node_limit, rng_seed):
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver

    class Supp(NeuralBnBSolver):
        def _lp_init(self):
            super()._lp_init()
            self._mem, self._rows, self._tree = {}, [], []
            self._rng = np.random.default_rng(rng_seed)

        def _logits(self, h_rows, z):
            with torch.no_grad():
                return self.model.policy(h_rows, z.expand(h_rows.size(0), -1)).numpy().astype(np.float64)

        def _chain(self, path, U):
            m = self.model.dynamics
            pos = {int(v): i for i, v in enumerate(U)}
            A0 = path[0]
            h = A0["h"][torch.as_tensor(U)].unsqueeze(0)
            z, tok = A0["z"], A0["tok"]
            with torch.no_grad():
                for p in path[1:]:
                    a = h[:, pos[int(p["var"])]]
                    z, tok = m.step(z, a, tok, float(p["dir"]))
                    h = m.var_dynamics(h, z, a)
            return h[0], z

        def _select_branch_var(self, h_vars, z, x, frac_idx, node, leaf_prob):
            bv, toks = super()._select_branch_var(h_vars, z, x, frac_idx, node, leaf_prob)
            par = self._mem.get(node.parent_id) if node.parent_id is not None else None
            if par is None:
                tok = None
            else:
                with torch.no_grad():
                    _, tok = self.model.dynamics.step(par["z"], par["h"][node.branch_var].unsqueeze(0),
                                                      par["tok"], float(node.branch_dir))
            me = dict(h=h_vars.detach().clone(), z=z.detach().clone(), tok=tok, parent=node.parent_id,
                      var=node.branch_var, dir=node.branch_dir)
            self._mem[node.node_id] = me
            self._tree.append([int(node.node_id), -1 if node.parent_id is None else int(node.parent_id),
                               int(node.depth)])
            if par is None:
                return bv, toks
            F = np.asarray(frac_idx, dtype=np.int64)
            Ft = torch.as_tensor(F)
            hf = h_vars[Ft]
            lf = self._logits(hf, z)
            assert int(F[int(np.argmax(lf))]) == int(bv)
            srt = np.sort(lf)[::-1]
            margin = float(srt[0] - srt[1]) if len(srt) > 1 else np.inf
            row = dict(node=int(node.node_id), depth=int(node.depth), nF=int(len(F)), fresh=int(bv),
                       margin=margin, margin_z=margin / max(float(lf.std()), 1e-12), k={})
            lfc = lf - lf.mean()
            path, cur = [me], me
            for k in range(1, max(KS) + 1):
                if cur["parent"] is None or cur["parent"] not in self._mem:
                    break
                cur = self._mem[cur["parent"]]
                path.insert(0, cur)
                if k not in KS:
                    continue
                A = path[0]
                acts = np.asarray([p["var"] for p in path[1:]], dtype=np.int64)
                U = np.unique(np.concatenate([F, acts]))
                hU, zd = self._chain(path, U)
                pos = {int(v): i for i, v in enumerate(U)}
                hd = hU[torch.as_tensor([pos[int(v)] for v in F])]
                hc, zc = A["h"][Ft], A["z"]
                dh = (hd - hc).norm(dim=-1, keepdim=True)
                eh = torch.as_tensor(self._rng.standard_normal(hc.shape), dtype=hc.dtype)
                hn = hc + eh / eh.norm(dim=-1, keepdim=True).clamp_min(1e-12) * dh
                ez = torch.as_tensor(self._rng.standard_normal(zc.shape), dtype=zc.dtype)
                zn = zc + ez / ez.norm().clamp_min(1e-12) * (zd - zc).norm()
                arms = {"copy": (hc, zc), "dyn": (hd, zd), "dynz": (hc, zd),
                        "hRzP": (hf, zd), "hPzR": (hd, z), "noise": (hn, zn)}
                res = {}
                for name, (hh, zz) in arms.items():
                    l = self._logits(hh, zz)
                    ch = int(F[int(np.argmax(l))])
                    res[name] = dict(
                        ch=ch, top1=int(ch == bv),
                        lerr=float(np.mean(((l - l.mean()) - lfc) ** 2)),
                        hmse=float(((hh - hf) ** 2).mean()),
                        cos_h=float(torch.nn.functional.cosine_similarity(hh, hf, dim=-1).mean()),
                        zmse=float(((zz - z) ** 2).mean()),
                        cos_z=float(torch.nn.functional.cosine_similarity(zz, z, dim=-1).mean()))
                row["k"][k] = res
            self._rows.append(row)
            return bv, toks

    cfg = SolverConfig(branch_mode="hybrid", neural_max_depth=10 ** 6, cut_mode="none",
                       size_weight=0.0, ctg_weight=0.0, time_limit=7200.0, node_limit=node_limit)
    return Supp(model, torch.device("cpu"), cfg)


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance, instance_hash
    torch.set_num_threads(1)
    tier, seed, node_limit = job
    A, b, c = instance(tier, seed, 0)
    s = make_solver(load_model(CKPT), node_limit, seed)
    t0 = time.perf_counter()
    r = s.solve(A, b, c)
    return dict(tier=tier, seed=seed, sha=instance_hash(A, b, c), nodes=int(r.n_nodes),
                wall=time.perf_counter() - t0, tree=s._tree, rows=s._rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--node_limit", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in open(out)} if out.exists() else set()
    jobs = [(a.tier, s, a.node_limit) for s in a.seeds if s not in done]
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, jobs):
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r["seed"], r["nodes"], len(r["rows"]), round(r["wall"]), flush=True)


if __name__ == "__main__":
    main()
