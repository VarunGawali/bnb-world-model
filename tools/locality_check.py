"""
Locality diagnostic for incremental graph dynamics (CPU, no training).

Along LP dives (largest LP value), at sampled steps a column j is fixed to 1
and the child LP is solved. We measure, grouped by bipartite graph distance
from j (d1 = rows of j, d2 = columns sharing a row with j, d3 = rows of d2
columns, d4+ = rest):
  * graph reach: share of columns / rows at each distance
  * LP-feature change: share of columns whose LP value x / reduced cost change,
    share of rows whose dual y changes
  * embedding change: relative change ||h'_i - h_i|| / ||h_i|| of every
    variable embedding (full re-encode of the child vs parent)
  * structural vs LP-induced: the child encoded with the parent's LP solution
    and only the new bounds ("structural only") vs the full child encoding
  * selective update: keep the parent embedding (copy) except for columns
    within distance <= d, which get the real child embedding; agreement of the
    completion-cost head's top choice and ranking with the full re-encode
  * encoder runtime breakdown (feature build, projections, message passing per
    layer, pooling) via forward hooks
python tools/locality_check.py --tier medium --seeds 740100 740101 740102 --steps 8
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from tools.imagined_dive import CKPT, FRAC, Head, _solver

HEAD_CC = "results/imagined_dive/head_cc.pt"


def _dist(A, j):
    rows1 = A[:, j] > 0
    cols2 = (A[rows1].sum(0) > 0); cols2[j] = False
    rows3 = (A[:, cols2].sum(1) > 0) & ~rows1
    dcol = np.full(A.shape[1], 4); dcol[cols2] = 2; dcol[j] = 0
    drow = np.full(A.shape[0], 5); drow[rows1] = 1; drow[rows3] = 3
    return dcol, drow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium"); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=8); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    m = load_model(CKPT)
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    enc = m.encoder
    # --- runtime hooks
    T = {}

    def hook(name):
        def pre(mod, inp): T.setdefault(name, []).append(-time.perf_counter())
        def post(mod, inp, out): T[name][-1] += time.perf_counter()
        return pre, post
    for name, mod in [("var_proj", enc.var_proj), ("con_proj", enc.con_proj), ("pool", enc.pool)] + \
            [(f"c2v[{i}]", c) for i, c in enumerate(enc.conv_c2v)] + [(f"v2c[{i}]", c) for i, c in enumerate(enc.conv_v2c)]:
        pre, post = hook(name); mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)

    R = dict(reach_col={}, reach_row={}, dx={}, drc={}, dy={}, dh={}, dh_struct={}, dh_lp={}, z_rel=[], z_struct_rel=[],
             sel={}, total_encode=[])
    for sd in a.seeds:
        A, b, c = instance(a.tier, sd, 0); A = np.asarray(A, float)
        s = _solver(m, A, b, c); n = A.shape[1]
        lo, basis = np.zeros(n), None
        traj = []
        for _ in range(400):
            r = s._lp_solve(lo, np.ones(n), basis)
            if not r.feasible or ((A @ lo) >= 1).all():
                break
            basis = r.basis
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0:
                break
            traj.append((lo.copy(), basis, r, cand))
            lo[int(cand[np.argmax(r.x[cand])])] = 1.0
        pick = np.linspace(0, len(traj) - 2, min(a.steps, len(traj) - 1)).astype(int)
        with torch.no_grad():
            for t in pick:
                lo0, b0, r0, cand0 = traj[t]
                j = int(cand0[np.argmax(r0.x[cand0])])
                lo1 = lo0.copy(); lo1[j] = 1.0
                r1 = s._lp_solve(lo1, np.ones(n), b0)
                dcol, drow = _dist(A, j)
                t0 = time.perf_counter(); h0, z0 = s._encode(r0.sol, lo0, np.ones(n)); R["total_encode"].append(time.perf_counter() - t0)
                h1, z1 = s._encode(r1.sol, lo1, np.ones(n))
                hs, zs = s._encode(r0.sol, lo1, np.ones(n))          # structural only: new bounds, old LP
                rel = lambda u, v: ((u - v).norm(dim=1) / v.norm(dim=1).clamp_min(1e-9)).numpy()
                dh, dhs, dhl = rel(h1, h0), rel(hs, h0), rel(h1, hs)
                x0, x1 = np.asarray(r0.sol["x"]), np.asarray(r1.sol["x"])
                rc0, rc1 = np.asarray(r0.sol["rc"]), np.asarray(r1.sol["rc"])
                y0, y1 = np.asarray(r0.sol["y"]), np.asarray(r1.sol["y"])
                for d in (0, 2, 4):
                    k = dcol == d
                    R["reach_col"].setdefault(d, []).append(k.mean())
                    R["dx"].setdefault(d, []).append(float((np.abs(x1 - x0)[k] > 1e-6).mean()))
                    R["drc"].setdefault(d, []).append(float((np.abs(rc1 - rc0)[k] > 1e-6).mean()))
                    R["dh"].setdefault(d, []).append(float(np.median(dh[k])))
                    R["dh_struct"].setdefault(d, []).append(float(np.median(dhs[k])))
                    R["dh_lp"].setdefault(d, []).append(float(np.median(dhl[k])))
                for d in (1, 3, 5):
                    k = drow == d
                    R["reach_row"].setdefault(d, []).append(k.mean())
                    R["dy"].setdefault(d, []).append(float((np.abs(y1 - y0)[k] > 1e-6).mean()))
                R["z_rel"].append(float((z1 - z0).norm() / z0.norm()))
                R["z_struct_rel"].append(float((zs - z0).norm() / z0.norm()))
                # selective update vs full re-encode, decisions of head_cc on the child's candidates
                cand1 = np.flatnonzero((r1.x > FRAC) & (r1.x < 1 - FRAC) & (lo1 < 0.5))
                if len(cand1) >= 2:
                    ct = torch.as_tensor(cand1)
                    full = head(h1[ct], z1).numpy()
                    for name, (hh, zz) in {"copy (no update)": (h0, z0),
                                           "update d<=2, copy z": (torch.where(torch.as_tensor(dcol <= 2)[:, None], h1, h0), z0),
                                           "update d<=2, new z": (torch.where(torch.as_tensor(dcol <= 2)[:, None], h1, h0), z1),
                                           "structural only": (hs, zs)}.items():
                        sc = head(hh[ct], zz).numpy()
                        R["sel"].setdefault(name, {"top1": [], "rho": []})
                        R["sel"][name]["top1"].append(float(np.argmax(sc) == np.argmax(full)))
                        R["sel"][name]["rho"].append(float(spearmanr(sc, full)[0]))
    M = lambda v: float(np.mean(v))
    out = dict(tier=a.tier, seeds=a.seeds, n_transitions=len(R["z_rel"]),
               reach_col={d: M(v) for d, v in R["reach_col"].items()}, reach_row={d: M(v) for d, v in R["reach_row"].items()},
               lp_x_changed={d: M(v) for d, v in R["dx"].items()}, lp_rc_changed={d: M(v) for d, v in R["drc"].items()},
               lp_y_changed={d: M(v) for d, v in R["dy"].items()},
               emb_rel_change_median={d: M(v) for d, v in R["dh"].items()},
               emb_rel_change_structural={d: M(v) for d, v in R["dh_struct"].items()},
               emb_rel_change_lp_induced={d: M(v) for d, v in R["dh_lp"].items()},
               z_rel_change=M(R["z_rel"]), z_rel_change_structural=M(R["z_struct_rel"]),
               selective={k: {q: M(v) for q, v in d.items()} for k, d in R["sel"].items()},
               encode_ms=1000 * M(R["total_encode"]),
               encoder_parts_ms={k: 1000 * float(np.mean(v)) for k, v in T.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
