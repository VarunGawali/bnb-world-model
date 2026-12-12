"""
real_child_check.py — does seeing the real child help the current scoring rule?

At sampled parent nodes of held-out instances, the same candidate shortlist
(top-k by the deployed MF-blend ranking) is ranked four ways:

  policy     the parent policy score (no lookahead)
  mf         most-fractional
  imagined   the Neural-Best depth-1 score on dynamics-predicted children:
               sum_dir [ r_hat(z'_d) + gamma * V(z'_d, h'_d) - w * S(z'_d, h'_d) ]
  real       the SAME score on real children: both child LPs solved and
             re-encoded with the encoder (infeasible child = closed subtree)

Each candidate is judged by outcomes that do not use the model:
  work       nodes needed to close both child subtrees under most-fractional
             branching with the optimal objective as a fixed cutoff (a node is
             counted iff its LP bound < opt - 1e-6; independent of node order).
             Capped at --node_cap per child (censored values recorded).
  sb         strong-branching product score from the real child LP gains.

Reported per method: mean regret in work (chosen - best in shortlist), share
of nodes where it picks the work-best candidate, and agreement with the
SB-best candidate. Run for several checkpoints (e.g. phase 3 vs. phase 4).

    PYTHONPATH=. python tools/real_child_check.py --checkpoints \
        checkpoints/highs_retrain/phase3_best.pt checkpoints/highs_retrain/phase4_final.pt \
        --tier easy --seeds 0 --n_instances 6 --out results/real_child/easy.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

EPS = 1e-6


# ---------------------------------------------------------------- outcomes
def subtree_nodes(lp, vlb, vub, cutoff, cap, warm=None):
    """Nodes with LP bound < cutoff in the subtree at (vlb, vub) under
    most-fractional branching. Returns (count, censored)."""
    stack = [(vlb.copy(), vub.copy(), warm)]
    count = 0
    while stack:
        lb, ub, basis = stack.pop()
        r = lp.solve(lb, ub, basis)
        if not r.feasible:
            if r.status not in ("infeasible",):
                raise RuntimeError(f"LP {r.status} in subtree count")
            continue
        if r.obj >= cutoff - EPS:
            continue
        count += 1
        if count >= cap:
            return count, True
        x = r.x
        frac = np.abs(x - np.round(x))
        j = int(np.argmax(frac))
        if frac[j] < 1e-6:          # integral and below cutoff: cannot happen
            continue                # with cutoff = optimum; treat as leaf
        for val in (0.0, 1.0):
            l2, u2 = lb.copy(), ub.copy()
            if val == 0.0:
                u2[j] = 0.0
            else:
                l2[j] = 1.0
            stack.append((l2, u2, r.basis))
    return count, False


# ---------------------------------------------------------------- model side
def load_model(path):
    from bnb_wm.model.world_model import BnBWorldModel
    from bnb_wm.training.checkpoint import load_weights_only
    m = BnBWorldModel()
    load_weights_only(m, path, device="cpu")
    m.eval()
    return m


def child_score(model, z, h, fmask, gamma, size_w):
    """r_hat + gamma * V - w * S for one child state (z [1,H], h [V,H])."""
    bvec = torch.zeros(h.size(0), dtype=torch.long)
    fm = fmask if fmask is not None and bool(fmask.any()) else None
    s = model.dynamics_reward_pred(z).reshape(-1)[0]
    s = s + gamma * model.value_pred(z, h, bvec, frac_mask=fm).reshape(-1)[0]
    if size_w:
        s = s - size_w * model.subtree_size_pred(z, h, bvec, frac_mask=fm).reshape(-1)[0]
    return float(s)


# ---------------------------------------------------------------- per instance
def run_instance(tier, seed, idx, ckpts, args, rng):
    from tools.run_benchmark import instance
    from tools.cut_opportunity import scip_reference
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.lp_backend import LPBackend
    import highspy

    A, b, c = instance(tier, seed, idx)
    opt, is_opt = scip_reference(A, b, c, args.ref_time)
    if not is_opt:
        return [], {"skipped": "reference not optimal"}

    models = {name: load_model(p) for name, p in ckpts.items()}
    cfg = SolverConfig(branch_mode="rollout", mf_blend_alpha=0.2, lookahead_k=args.k,
                       lookahead_depth=1, size_weight=1.0, ctg_weight=0.0,
                       use_reward_return=True, cut_mode="none")
    solvers = {}
    for name, m in models.items():
        s = NeuralBnBSolver(m, torch.device("cpu"), cfg)
        s._A, s._b, s._c = A, b, c
        s._m0, s._n = A.shape
        s._reset_instance_state()
        s._lp_init()
        solvers[name] = s
    n = A.shape[1]
    # a separate LP backend for outcome measurement
    lp_out = LPBackend(highspy, A, b, c)
    ref = next(iter(solvers.values()))

    # ---- sample parent nodes by random dives (MF branching, random direction)
    parents = []
    for dive in range(args.dives):
        vlb, vub = np.zeros(n), np.ones(n)
        for depth in range(args.max_depth + 1):
            r = ref._lp_solve(vlb, vub, None)
            if not r.feasible or r.obj >= opt - EPS:
                break
            frac = np.abs(r.x - np.round(r.x))
            if frac.max() < 1e-6:
                break
            if depth >= args.min_depth and rng.random() < args.keep_prob:
                parents.append((vlb.copy(), vub.copy(), depth))
            j = int(np.argmax(frac))
            if rng.random() < 0.5:
                vub[j] = 0.0
            else:
                vlb[j] = 1.0
    rng.shuffle(parents)
    parents = parents[: args.parents_per_instance]

    rows, info = [], {"opt": opt, "n_parents": len(parents)}
    for vlb, vub, depth in parents:
        r = ref._lp_solve(vlb, vub, None)
        x = r.x
        frac = np.abs(x - np.round(x))
        frac_idx = np.flatnonzero(frac > 1e-4)
        if len(frac_idx) < 2:
            continue
        rec = {"tier": tier, "seed": seed, "idx": idx, "depth": depth,
               "parent_lp": r.obj, "n_frac": int(len(frac_idx))}

        # shortlist = deployed MF-blend top-k (same for every checkpoint: the
        # blend is 80% fractionality; use the reference checkpoint's ranking)
        h0, z0 = ref._encode(r.sol, vlb, vub)
        sc = ref._policy_scores(h0, z0, x).cpu().numpy()
        order = frac_idx[np.argsort(-sc[frac_idx])]
        cands = [int(v) for v in order[: args.k]]
        rec["cands"] = cands

        # ---- outcomes (model-free)
        work, censored, sb = [], [], []
        child_lps = {}
        for v in cands:
            w_tot, cen, gains = 0, False, []
            for val in (0.0, 1.0):
                l2, u2 = vlb.copy(), vub.copy()
                if val == 0.0:
                    u2[v] = 0.0
                else:
                    l2[v] = 1.0
                cr = lp_out.solve(l2, u2, r.basis)
                child_lps[(v, val)] = (l2, u2, cr)
                if not cr.feasible:
                    gains.append(opt - r.obj)            # closed: maximal gain
                    continue
                gains.append(max(cr.obj - r.obj, 0.0))
                cnt, cz = subtree_nodes(lp_out, l2, u2, opt, args.node_cap, cr.basis)
                w_tot += cnt
                cen = cen or cz
            work.append(w_tot)
            censored.append(cen)
            sb.append(max(gains[0], 1e-6) * max(gains[1], 1e-6))
        rec["work"], rec["censored"], rec["sb"] = work, censored, sb
        rec["mf"] = [float(frac[v]) for v in cands]

        # ---- model scores per checkpoint
        rec["scores"] = {}
        for name, s in solvers.items():
            m = models[name]
            h, z = s._encode(r.sol, vlb, vub)
            pol = s.model.policy_scores(h, z, torch.zeros(n, dtype=torch.long))
            valid = torch.zeros(n, dtype=torch.bool)
            valid[torch.as_tensor(frac_idx)] = True
            imag, real, pol_s = [], [], []
            ext = {k: [] for k in ("imag_bprod", "imag_bmin", "imag_bsum", "real_vprod", "real_vmin")}
            with torch.no_grad():
                # parent value estimate (same scale as the bound / value heads)
                bv0 = torch.zeros(h.size(0), dtype=torch.long)
                fm0 = torch.as_tensor(np.abs(x - np.round(x)) > 1e-4)
                v_par = float(m.value_pred(z, h, bv0, frac_mask=fm0 if bool(fm0.any()) else None).reshape(-1)[0])
                dvec = torch.tensor([1.0, -1.0])
                for v in cands:
                    # SB-style product of predicted bound gains (imagined children)
                    zf, _, _ = m.dynamics_step_full_batched(
                        z.expand(2, -1), h[v].unsqueeze(0).expand(2, -1),
                        h.unsqueeze(0).expand(2, -1, -1), None, dvec)
                    # parent reference from the same (bound) head, same scale
                    g = (m.dynamics_bound_pred(zf).reshape(-1)
                         - float(m.dynamics_bound_pred(z).reshape(-1)[0])).clamp_min(1e-6)
                    ext["imag_bprod"].append(float(g[0] * g[1]))
                    ext["imag_bmin"].append(float(g.min()))
                    ext["imag_bsum"].append(float(g.sum()))
                    pol_s.append(float(pol[v]))
                    imag.append(float(m.rollout_candidate(
                        z, h, v, depth=1, gamma=cfg.lookahead_gamma,
                        valid_mask=valid, past_tokens=None, size_weight=1.0,
                        ctg_weight=0.0, branch_factor=cfg.branch_factor,
                        use_reward_return=True)))
                    tot = 0.0
                    vg = []
                    for val in (0.0, 1.0):
                        l2, u2, cr = child_lps[(v, val)]
                        if not cr.feasible:
                            tot += args.closed_bonus
                            vg.append(1.0)           # closed child: full normalised gain
                            continue
                        hc, zc = s._encode(cr.sol, l2, u2)
                        fm = torch.as_tensor(np.abs(cr.x - np.round(cr.x)) > 1e-4)
                        tot += child_score(m, zc, hc, fm, cfg.lookahead_gamma, 1.0)
                        bvc = torch.zeros(hc.size(0), dtype=torch.long)
                        vc = float(m.value_pred(zc, hc, bvc, frac_mask=fm if bool(fm.any()) else None).reshape(-1)[0])
                        vg.append(max(vc - v_par, 1e-6))
                    real.append(tot)
                    ext["real_vprod"].append(vg[0] * vg[1])
                    ext["real_vmin"].append(min(vg))
            rec["scores"][name] = {"policy": pol_s, "imagined": imag, "real": real, **ext}
        rows.append(rec)
    return rows, info


# ---------------------------------------------------------------- summary
def summarize(rows, names):
    out = {}
    methods = [("mf", lambda r: r["mf"]), ("sb_oracle", lambda r: r["sb"])]
    for nm in names:
        for key in ("policy", "imagined", "real", "imag_bprod", "imag_bmin", "imag_bsum",
                    "real_vprod", "real_vmin"):
            methods.append((f"{nm}:{key}", (lambda r, nm=nm, key=key: r["scores"][nm][key])))
    for label, f in methods:
        reg, hit, sbhit = [], [], []
        for r in rows:
            sc = np.asarray(f(r), float)
            w = np.asarray(r["work"], float)
            pick = int(np.argmax(sc))
            reg.append(w[pick] - w.min())
            hit.append(w[pick] <= w.min())
            sbhit.append(pick == int(np.argmax(r["sb"])))
        out[label] = {"mean_regret": float(np.mean(reg)), "median_regret": float(np.median(reg)),
                      "picks_work_best": float(np.mean(hit)), "agrees_sb": float(np.mean(sbhit))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--tier", default="easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_instances", type=int, default=6)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dives", type=int, default=6)
    ap.add_argument("--min_depth", type=int, default=4)
    ap.add_argument("--max_depth", type=int, default=14)
    ap.add_argument("--keep_prob", type=float, default=0.35)
    ap.add_argument("--parents_per_instance", type=int, default=5)
    ap.add_argument("--node_cap", type=int, default=1500)
    ap.add_argument("--closed_bonus", type=float, default=10.0)
    ap.add_argument("--ref_time", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    stems = [Path(p).stem for p in a.checkpoints]
    # label by folder/stem when two checkpoints share a file name
    ckpts = {(f"{Path(p).parent.name}/{Path(p).stem}" if stems.count(Path(p).stem) > 1
              else Path(p).stem): p for p in a.checkpoints}
    assert len(ckpts) == len(a.checkpoints), "checkpoint labels collide"
    rng = np.random.default_rng(a.seed)
    rows, infos = [], []
    t = time.perf_counter()
    for s in a.seeds:
        for i in range(a.n_instances):
            r, info = run_instance(a.tier, s, i, ckpts, a, rng)
            rows += r
            infos.append({"seed": s, "idx": i, **info})
            print(f"seed {s} inst {i}: {len(r)} parents ({time.perf_counter()-t:.0f}s)", flush=True)
    summ = summarize(rows, list(ckpts))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "instances": infos, "summary": summ,
                               "rows": rows}, indent=1))
    cens = np.mean([any(r["censored"]) for r in rows]) if rows else 0
    lines = [f"{a.tier}: {len(rows)} parent nodes, shortlist k={a.k}, node cap {a.node_cap} "
             f"(parents with a censored candidate: {100*cens:.0f}%)",
             f"{'method':28s} {'mean regret':>12s} {'median':>8s} {'work-best':>10s} {'= SB-best':>10s}"]
    for k_, v in summ.items():
        lines.append(f"{k_:28s} {v['mean_regret']:12.1f} {v['median_regret']:8.1f} "
                     f"{100*v['picks_work_best']:9.0f}% {100*v['agrees_sb']:9.0f}%")
    s_ = "\n".join(lines)
    out.with_suffix(".md").write_text(f"```\n{s_}\n```\n")
    print(s_)


if __name__ == "__main__":
    main()
