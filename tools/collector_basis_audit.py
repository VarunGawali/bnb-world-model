"""
Training-data compatibility audit for the warm-start bug (job 009c, v3 data).

Replays tools/collect_sb_product.search (unchanged since commit 34baca7, the
collection commit) in lockstep in two LP modes:
  L  legacy  (= how data/sb_product was collected: parent basis never installed;
              every probe starts from the previous probe's state, every child
              solve from the previous child solve's state)
  P  parent  (corrected: node.basis installed)
The tree follows the LEGACY trajectory (the recorded data). At every expanded
node both modes see identical bounds; P's node LP is the parent-mode solve of
the same child in the same order. Per node we compare:
  - candidate sets, product-SB gains/scores, SB winner;
  - node LP primal x, duals y, reduced costs, slack, basis status;
  - the 19-dim variable features the model consumes (per column);
  - frozen v3 encoder outputs (h_vars, z), v3 policy choice, and its SB regret;
  - LP work (probe + child iterations).
Also: the trajectory the P-mode collector would take (its own SB winner).

python tools/collector_basis_audit.py --easy 1200:0 1200:1 1200:2 1200:3 --medium 1300:0 1300:1 \
    --out results/latent_corr/collector_basis_audit.jsonl
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bnb_wm.threads import limit as _threads_limit
if __name__ == "__main__":
    _threads_limit()
import argparse, heapq, json, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

LIMITS = {"easy": 150, "medium": 100}          # job 009c --max_nodes
VCOLS = {3: "at_lb", 4: "at_ub", 5: "basis_status", 6: "rc_norm", 13: "x", 14: "frac", 16: "n_tight"}


def _job(args):
    tier, seed, idx = args
    from bnb_wm.threads import torch_threads, runtime_info, check as tcheck
    torch_threads(1)
    import highspy, torch
    from bnb_wm.solver.lp_backend import LPBackend
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    from tools.collect_sb_product import CaptureFeatures, checked_objective
    from tools.sb_imitation_eval import EPS, candidates, child_bounds, label, solve
    from tools.real_child_check import load_model
    from tools.latent_prop_solver import CKPT
    from tools.run_benchmark import instance, instance_hash

    A, b, c = instance(tier, seed, idx)

    def mk(capture):
        s = NeuralBnBSolver(CaptureFeatures() if capture else load_model(CKPT), torch.device("cpu"))
        s._A, s._b, s._c = A, b, c
        s._m0, s._n = A.shape
        s._reset_instance_state()
        return s
    cap, net = mk(True), mk(False)

    be = {m: (LPBackend(highspy, A, b, c, basis_mode=mode), LPBackend(highspy, A, b, c, basis_mode=mode))
          for m, mode in (("L", "legacy"), ("P", "parent"))}
    for lp, pr in be.values():
        for x in (lp, pr):
            x._model.setOptionValue("threads", 1)
    cap._lp = net._lp = be["L"][0]          # _encode reads struct_version (no cuts: constant)
    lo, hi = np.zeros_like(c), np.ones_like(c)
    rootL, rootP = solve(be["L"][0], lo, hi, None), solve(be["P"][0], lo, hi, None)
    _, inc = cap._primal_heuristic(rootL.x)
    cutoff = checked_objective(A, b, c, inc)
    queue = [(rootL.obj, 0, 0, lo, hi, rootL, rootP)]
    nodes, t0 = [], time.perf_counter()
    while queue and queue[0][0] < cutoff - EPS and len(nodes) < LIMITS[tier]:
        bound, nid, depth, lo, hi, nL, nP = heapq.heappop(queue)
        jsL = candidates(nL.x)
        if not len(jsL):
            cutoff = min(cutoff, checked_objective(A, b, c, nL.x.round()))
            continue
        jsP = candidates(nP.x)
        rec = dict(depth=depth, nid=nid)
        # --- labels, same probing sequence as the collector (candidates in index order, 0 then 1)
        it = {}
        g = {}
        for m, nd in (("L", nL), ("P", nP)):
            pr = be[m][1]; i0 = pr.lp_iters
            gains, infeas = label(pr, lo, hi, nd, cutoff)
            it[m + "_probe"] = pr.lp_iters - i0
            g[m] = gains
        common = np.intersect1d(jsL, jsP)
        sL = np.maximum(g["L"][jsL], EPS).prod(axis=1)
        sPfull = np.maximum(g["P"][jsP], EPS).prod(axis=1)
        jL = int(jsL[int(sL.argmax())]); jP = int(jsP[int(sPfull.argmax())])
        scL = {int(j): float(s) for j, s in zip(jsL, sL)}
        scP = {int(j): float(s) for j, s in zip(jsP, sPfull)}
        cs = np.array([[scL[int(j)], scP[int(j)]] for j in common])
        gl = g["L"][common].ravel(); gp = g["P"][common].ravel()
        rec.update(nF_L=len(jsL), nF_P=len(jsP), cand_same=bool(np.array_equal(jsL, jsP)),
                   cand_jacc=len(common) / max(len(np.union1d(jsL, jsP)), 1),
                   sb_win_same=jL == jP, gain_maxabs=float(np.nanmax(np.abs(gl - gp))) if len(gl) else 0.0,
                   gain_rel=float(np.nanmax(np.abs(gl - gp) / np.maximum(np.abs(gl), 1e-6))) if len(gl) else 0.0,
                   score_spear=None)
        if len(common) > 2 and cs[:, 0].std() > 0 and cs[:, 1].std() > 0:
            from scipy.stats import spearmanr
            rec["score_spear"] = float(spearmanr(cs[:, 0], cs[:, 1]).correlation)
        # --- node LP solution differences
        sl, sp = nL.sol, nP.sol
        rec.update(obj_diff=abs(nL.obj - nP.obj),
                   x_maxabs=float(np.max(np.abs(sl["x"] - sp["x"]))),
                   y_maxabs=float(np.max(np.abs(np.asarray(sl["y"]) - np.asarray(sp["y"])))),
                   rc_maxabs=float(np.max(np.abs(np.asarray(sl["rc"]) - np.asarray(sp["rc"])))),
                   slack_maxabs=float(np.max(np.abs(np.asarray(sl["slack"]) - np.asarray(sp["slack"])))),
                   basis_col_diff=float(np.mean(np.array([int(s) for s in sl["col_status"]]) != np.array([int(s) for s in sp["col_status"]]))),
                   basis_row_diff=float(np.mean(np.array([int(s) for s in sl["row_status"]]) != np.array([int(s) for s in sp["row_status"]]))))
        # --- model input features
        vfL, cfL = cap._encode(sl, lo, hi); vfP, cfP = cap._encode(sp, lo, hi)
        rec["vf_col_diff"] = {name: float(np.mean(np.abs(vfL[:, k] - vfP[:, k]) > 1e-9)) for k, name in VCOLS.items()}
        rec["vf_any_diff"] = float(np.mean(np.any(np.abs(vfL - vfP) > 1e-9, axis=1)))
        rec["cf_any_diff"] = float(np.mean(np.any(np.abs(cfL - cfP) > 1e-9, axis=1)))
        # --- frozen v3 encoder + policy
        hL, zL = net._encode(sl, lo, hi); hP, zP = net._encode(sp, lo, hi)
        pL = net._policy_scores(hL, zL, sl["x"]).numpy(); pP = net._policy_scores(hP, zP, sp["x"]).numpy()
        z_rel = float((zL - zP).norm() / max(float(zL.norm()), 1e-9))
        h_rel = float((hL - hP).norm() / max(float(hL.norm()), 1e-9))
        vL = int(jsL[int(np.argmax(pL[jsL]))]); vP = int(jsP[int(np.argmax(pP[jsP]))])
        mL, mP = max(scL.values()), max(scP.values())
        rec.update(z_rel=z_rel, h_rel=h_rel, pol_same=vL == vP,
                   pol_spear=None,
                   regret_L=1 - scL[vL] / mL,                     # v3 on legacy input, legacy labels
                   regret_P=1 - scP[vP] / mP,                     # v3 on parent input, parent labels
                   regret_LonP=(1 - scP[vL] / mP) if vL in scP else None)
        if len(common) > 2:
            from scipy.stats import spearmanr
            rec["pol_spear"] = float(spearmanr(pL[common], pP[common]).correlation)
        # --- expand along the LEGACY winner (the recorded data); stage children in both modes
        for value in (0, 1):
            lower, upper = child_bounds(lo, hi, jL, value)
            i0 = be["L"][0].lp_iters; chL = solve(be["L"][0], lower, upper, nL.basis); it.setdefault("L_child", 0)
            it["L_child"] += be["L"][0].lp_iters - i0
            i0 = be["P"][0].lp_iters; chP = solve(be["P"][0], lower, upper, nP.basis); it.setdefault("P_child", 0)
            it["P_child"] += be["P"][0].lp_iters - i0
            if chL.feasible != chP.feasible or (chL.feasible and abs(chL.obj - chP.obj) > 1e-6 * max(1, abs(chL.obj))):
                rec["child_mismatch"] = rec.get("child_mismatch", 0) + 1
            if chL.feasible and chL.obj < cutoff - EPS:
                heapq.heappush(queue, (chL.obj, 2 * len(nodes) + 1 + value, depth + 1, lower, upper, chL, chP))
        rec["iters"] = it
        nodes.append(rec)
    ti = runtime_info()
    return dict(tier=tier, seed=seed, idx=idx, sha=instance_hash(A, b, c), n=len(nodes), wall=time.perf_counter() - t0,
                basis_counts={m: [x.basis_counts for x in be[m]] for m in be}, nodes=nodes,
                threads=ti, thread_violations=tcheck(ti))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--easy", nargs="*", default=[])
    ap.add_argument("--medium", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(t, int(s.split(":")[0]), int(s.split(":")[1])) for t, L in (("easy", a.easy), ("medium", a.medium)) for s in L]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["tier"], r["seed"], r["idx"]) for r in map(json.loads, open(out))} if out.exists() else set()
    ctx = get_context("spawn")
    for j in jobs:
        if j in done:
            continue
        with ctx.Pool(1) as pool:
            r = pool.apply(_job, (j,))
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        N = r["nodes"]
        print(j, r["n"], f"{r['wall']:.0f}s", "sb_win_same", np.mean([n["sb_win_same"] for n in N]).round(3),
              "pol_same", np.mean([n["pol_same"] for n in N]).round(3), flush=True)


if __name__ == "__main__":
    main()
