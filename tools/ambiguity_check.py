"""
Transition-ambiguity diagnostic (CPU, no training).

Question: for an identical parent node and identical intervention (branch
x_j <= 0 or x_j >= 1), is the observed child LP state — and everything the
model derives from it — uniquely determined, or does it depend on HiGHS's
solve history / initialisation?

Parents: dives from the root along the v3 policy's top-1 fractional variable
with random directions, to a random depth 0..max_depth, solved on one
persistent HiGHS object (as in data collection / the main search).
Interventions: both children of the v3 top-1 variable at the parent.

Each child LP (mathematically identical) is solved under these conditions:
  same settings, different history / initialisation
    main   main persistent backend, warm from the parent basis (collection-like)
    cold   fresh backend, no basis
    warm   fresh backend, parent basis
    alt    fresh backend: root -> sibling-of-parent -> parent (different
           history, possibly another optimal parent basis), child warm from it
    probe  fresh backend: parent, then 5 other candidate children (warm from
           the parent basis, no clearing), then the target child
  deliberately changed settings (cold start)
    primal primal simplex
    seed   dual simplex with another random_seed
    ipm    interior point + crossover

Measured pairwise over conditions (grouped "history" = first five, "settings"
= all vs cold):
  LP objective (abs/rel), primal x, duals y, reduced costs (relative L2),
  fractional-set Jaccard, dual degeneracy of the child,
  global embedding z and candidate variable embeddings (relative L2),
  policy top-1 agreement (each on its own candidate set) and Spearman on
  shared candidates, strong-branching (product) winner within each
  condition's policy top-k (SB scores computed once per candidate: child LP
  objectives do not depend on the vertex).

python tools/ambiguity_check.py --tier medium --seeds 750000 ... --parents 10 \
    --out results/ambiguity/medium.json
"""
import argparse, itertools, json, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

CKPT = "checkpoints/v3/joint/phase4_best.pt"
TOL = 1e-4
HIST = ["main", "cold", "warm", "alt", "probe"]
SETT = ["primal", "seed", "ipm"]


def _frac(x, lo, hi):
    return np.flatnonzero((x > TOL) & (x < 1 - TOL) & (lo < hi))


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-12))


def _kid(lo, hi, j, up):
    lo, hi = lo.copy(), hi.copy()
    if up:
        lo[j] = 1.0
    else:
        hi[j] = 0.0
    return lo, hi


def _job(job):
    import highspy
    from bnb_wm.solver.lp_backend import LPBackend
    from tools.imagined_dive import _solver
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, n_par, max_depth, topk = job
    A, b, c = instance(tier, seed, 0)
    A = np.asarray(A, float); b = np.asarray(b, float); c = np.asarray(c, float)
    m = load_model(CKPT)
    s = _solver(m, A, b, c)
    n = A.shape[1]
    rng = np.random.default_rng(seed)

    def fresh(**opts):
        lpb = LPBackend(highspy, A, b, c)
        for k, v in opts.items():
            lpb._model.setOptionValue(k, v)
        return lpb

    def enc(sol, lo, hi):
        h, z = s._encode(sol, lo, hi)
        p = s._policy_scores(h, z, sol["x"]).cpu().numpy()
        return h.cpu().numpy(), z.cpu().numpy().ravel(), p

    sb_cache = {}

    def sb(lo, hi, j, pobj, basis):
        key = (lo.tobytes(), hi.tobytes(), j)
        if key not in sb_cache:
            g = []
            for up in (True, False):
                l2, h2 = _kid(lo, hi, j, up)
                lpb = fresh()
                r = lpb.solve(l2, h2, basis)
                if r.status == "infeasible":
                    g.append(1e3)
                elif r.status != "optimal":
                    g.append(np.nan)
                else:
                    g.append(max(r.obj - pobj, 1e-6))
            sb_cache[key] = g[0] * g[1]
        return sb_cache[key]

    root_lo, root_hi = np.zeros(n), np.ones(n)
    out = []
    t0 = time.perf_counter()
    for p in range(n_par):
        depth = int(rng.integers(0, max_depth + 1))
        lo, hi = root_lo.copy(), root_hi.copy()
        r = s._lp.solve(lo, hi, None)
        path = []                      # (lo, hi) of each ancestor, root first
        ok = r.status == "optimal"
        for d in range(depth):
            fr = _frac(r.x, lo, hi)
            if len(fr) == 0:
                ok = False; break
            _, _, pol = enc(r.sol, lo, hi)
            j = int(fr[np.argmax(pol[fr])])
            path.append((lo, hi, j))
            up = bool(rng.random() < 0.5)
            lo2, hi2 = _kid(lo, hi, j, up)
            r2 = s._lp.solve(lo2, hi2, r.basis)
            if r2.status != "optimal":
                lo2, hi2 = _kid(lo, hi, j, not up)
                r2 = s._lp.solve(lo2, hi2, r.basis)
                if r2.status != "optimal":
                    ok = False; break
            lo, hi, r = lo2, hi2, r2
        if not ok:
            continue
        fr = _frac(r.x, lo, hi)
        if len(fr) < 2:
            continue
        pr = r
        _, _, pol = enc(pr.sol, lo, hi)
        j = int(fr[np.argmax(pol[fr])])
        others = [int(k) for k in rng.permutation(fr) if k != j][:5]
        for up in (True, False):
            clo, chi = _kid(lo, hi, j, up)
            res = {}
            res["main"] = s._lp.solve(clo, chi, pr.basis)
            res["cold"] = fresh().solve(clo, chi, None)
            res["warm"] = fresh().solve(clo, chi, pr.basis)
            # alternative history
            lpb = fresh()
            rr = lpb.solve(root_lo, root_hi, None)
            if path:
                plo, phi, pj = path[-1]
                # sibling of the parent: same grandparent, other direction
                sib_up = lo[pj] < 0.5
                slo, shi = _kid(plo, phi, pj, sib_up)
                rs = lpb.solve(slo, shi, rr.basis)
                bas = rs.basis if rs.status == "optimal" else rr.basis
            else:
                k0 = others[0] if others else j
                rs = lpb.solve(*_kid(lo, hi, k0, True), rr.basis)
                bas = rs.basis if rs.status == "optimal" else rr.basis
            rp = lpb.solve(lo, hi, bas)
            res["alt"] = lpb.solve(clo, chi, rp.basis if rp.status == "optimal" else None)
            # probe history
            lpb = fresh()
            rp = lpb.solve(lo, hi, pr.basis)
            for k in others:
                lpb.solve(*_kid(lo, hi, k, bool(rng.random() < 0.5)), pr.basis)
            res["probe"] = lpb.solve(clo, chi, pr.basis)
            res["primal"] = fresh(simplex_strategy=4).solve(clo, chi, None)
            res["seed"] = fresh(random_seed=7).solve(clo, chi, None)
            res["ipm"] = fresh(solver="ipm", run_crossover="on").solve(clo, chi, None)
            st = {k: v.status for k, v in res.items()}
            if st["cold"] != "optimal":
                out.append(dict(seed=seed, depth=depth, up=up, status=st)); continue
            E = {}
            for k, v in res.items():
                if v.status != "optimal":
                    continue
                h, z, pp = enc(v.sol, clo, chi)
                frk = _frac(v.x, clo, chi)
                rc = np.asarray(v.sol["rc"]); bs = np.asarray(v.sol["basis_status"])
                degen = int(((bs != 1) & (np.abs(rc) < 1e-9) & (clo < chi)).sum())
                xv = np.asarray(v.x)
                pdegen = int(((bs == 1) & ((xv < 1e-9) | (xv > 1 - 1e-9))).sum())
                topc = frk[np.argsort(-pp[frk])][:topk] if len(frk) else frk
                E[k] = dict(obj=v.obj, x=v.x, y=np.asarray(v.sol["y"]), rc=rc, fr=frk, h=h, z=z,
                            p=pp, degen=degen, pdegen=pdegen, bs=bs, top1=int(topc[0]) if len(topc) else -1, topc=topc)
            # SB winner within each condition's policy top-k (scores invariant per candidate)
            for k, e in E.items():
                if len(e["topc"]) == 0:
                    e["sbwin"] = -1; continue
                sc = [sb(clo, chi, int(v), e["obj"], res["cold"].basis) for v in e["topc"]]
                e["sbwin"] = int(e["topc"][int(np.nanargmax(sc))])
            pairs = {}
            for a_, b_ in itertools.combinations(E.keys(), 2):
                ea, eb = E[a_], E[b_]
                fa, fb = set(ea["fr"].tolist()), set(eb["fr"].tolist())
                uni = fa | fb; sh = np.array(sorted(fa & fb), dtype=int)
                rec = dict(
                    dobj=abs(ea["obj"] - eb["obj"]),
                    dobj_rel=abs(ea["obj"] - eb["obj"]) / max(abs(ea["obj"]), 1e-9),
                    dx=_rel(ea["x"], eb["x"]), dy=_rel(ea["y"], eb["y"]), drc=_rel(ea["rc"], eb["rc"]),
                    jac=len(fa & fb) / len(uni) if uni else 1.0,
                    dz=_rel(ea["z"], eb["z"]),
                    top1_same=int(ea["top1"] == eb["top1"]),
                    sb_same=int(ea["sbwin"] == eb["sbwin"]),
                    x_same=int(np.max(np.abs(ea["x"] - eb["x"])) < 1e-6),
                    bs_diff=float(np.mean(ea["bs"] != eb["bs"])),
                )
                cand = np.array(sorted(uni), dtype=int)
                if len(cand):
                    rec["dh"] = float(np.mean([_rel(ea["h"][v], eb["h"][v]) for v in cand]))
                if len(sh) >= 3:
                    rec["rho"] = float(spearmanr(ea["p"][sh], eb["p"][sh]).correlation)
                pairs[f"{a_}|{b_}"] = rec
            out.append(dict(seed=seed, depth=depth, up=up, status=st, n_frac=len(E["cold"]["fr"]),
                            degen=E["cold"]["degen"], pdegen=E["cold"]["pdegen"], pairs=pairs))
    return dict(seed=seed, items=out, time=time.perf_counter() - t0)


def summarise(items):
    def agg(names, filt):
        vals = {}
        for it in items:
            for key, rec in it.get("pairs", {}).items():
                a_, b_ = key.split("|")
                if filt(a_, b_, names):
                    for k, v in rec.items():
                        if v == v:
                            vals.setdefault(k, []).append(v)
        return {k: (float(np.mean(v)), float(np.median(v)), len(v)) for k, v in vals.items()}
    hist = agg(HIST, lambda a, b, N: a in N and b in N)
    sett = agg(SETT, lambda a, b, N: (a == "cold" and b in N) or (b == "cold" and a in N))
    # main (collection-like) vs fresh warm: the specific contrast for our training data
    mw = agg(None, lambda a, b, N: {a, b} == {"main", "warm"})
    mc = agg(None, lambda a, b, N: {a, b} == {"main", "cold"})
    return dict(history=hist, settings=sett, main_vs_warm=mw, main_vs_cold=mc,
                n_items=sum(1 for it in items if "pairs" in it),
                n_frac=float(np.mean([it["n_frac"] for it in items if "pairs" in it])),
                degen=float(np.mean([it["degen"] for it in items if "pairs" in it])),
                pdegen=float(np.mean([it["pdegen"] for it in items if "pairs" in it])),
                bad_status=[it["status"] for it in items if any(v != "optimal" for v in it["status"].values())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--parents", type=int, default=10)
    ap.add_argument("--max_depth", type=int, default=6)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, sd, a.parents, a.max_depth, a.topk) for sd in a.seeds]
    with Pool(a.workers) as pool:
        res = pool.map(_job, jobs)
    items = [it for r in res for it in r["items"]]
    S = summarise(items)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(args=vars(a), summary=S, items=items, times=[r["time"] for r in res]),
              open(a.out, "w"))
    keys = ["dobj", "dobj_rel", "x_same", "bs_diff", "dx", "dy", "drc", "jac", "dz", "dh", "top1_same", "rho", "sb_same"]
    print(f"{a.tier}: {S['n_items']} interventions, mean |frac| {S['n_frac']:.1f}, "
          f"dual-degenerate nonbasics {S['degen']:.1f}, primal-degenerate basics {S['pdegen']:.1f}, non-optimal statuses {len(S['bad_status'])}")
    for grp in ("history", "main_vs_warm", "main_vs_cold", "settings"):
        g = S[grp]
        print(f"  {grp:13s} " + "  ".join(f"{k}={g[k][0]:.3g}" for k in keys if k in g))


if __name__ == "__main__":
    main()
