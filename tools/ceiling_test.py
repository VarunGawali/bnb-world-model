"""
Ceiling test for counterfactual (lookahead) diving: how much can exact one-step
lookahead improve a whole dive? A dynamics model that imagines candidate
children can at best reproduce this gain, so it bounds the dynamics model's
possible worth for diving.

Each dive is LP-assisted (as in tools/imagined_dive.py): at every step the LP
is solved, a fractional column is fixed to 1, and an exact repair finishes the
cover. Dive rules:
  lp           largest LP value
  head         completion-cost head on embeddings refreshed every 2 fixings
               (copied in between) -- the deployed learned dive
  head_bound   head shortlists 4; take the one whose real child LP bound is lowest
  head_oracle  head shortlists 4; complete each child with LP diving + repair and
               take the cheapest (exact one-step counterfactual = ceiling)
  lp_oracle    as head_oracle, but shortlist = 4 largest LP values

python tools/ceiling_test.py --tier medium --seeds 0 2 3 --n 5 --out results/ceiling/medium_std.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.imagined_dive import CKPT, FRAC, Head, _continue, _repair, _solver

HEAD_CC = "results/imagined_dive/head_cc.pt"
RULES = ["lp", "head", "head_bound", "head_oracle", "lp_oracle"]


def _dive(A, c, s, head, rule, K=4, refresh=2, max_steps=400):
    n = A.shape[1]
    lo, hi = np.zeros(n), np.ones(n)
    basis, h, z, since = None, None, None, 0
    t0, lps, encs = time.perf_counter(), 0, 0
    with torch.no_grad():
        for _ in range(max_steps):
            r = s._lp_solve(lo, hi, basis); lps += 1
            if not r.feasible:
                break
            basis = r.basis
            if ((A @ lo) >= 1).all():
                break
            cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
            if len(cand) == 0:
                lo = np.maximum(lo, np.round(r.x))
                break
            if rule.startswith("lp"):
                order = cand[np.argsort(-r.x[cand], kind="stable")]
            else:
                if h is None or since >= refresh:
                    h, z = s._encode(r.sol, lo, hi); encs += 1; since = 0
                since += 1
                sc = head(h[torch.as_tensor(cand)], z).numpy()
                order = cand[np.argsort(-sc, kind="stable")]
            if rule in ("lp", "head"):
                j = int(order[0])
            else:
                short = order[:K]
                vals = []
                for jj in short:
                    lj = lo.copy(); lj[jj] = 1.0
                    if rule == "head_bound":
                        rc = s._lp_solve(lj, hi, basis); lps += 1
                        vals.append(rc.obj if rc.feasible else np.inf)
                    else:
                        vals.append(_continue(A, c, s, lj, basis))
                j = int(short[int(np.argmin(vals))])      # ties -> earlier in order
            lo[j] = 1.0
    x = _repair(A, c, lo > 0.5)
    return float(c @ x), time.perf_counter() - t0, lps, encs


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, rules = job
    A, b, c = instance(tier, seed, idx)
    A = np.asarray(A, float)
    s = _solver(load_model(CKPT), A, b, c)
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    out = dict(tier=tier, seed=seed, idx=idx, rules={})
    for rule in rules:
        cost, t, lps, encs = _dive(A, c, s, head, rule)
        out["rules"][rule] = dict(cost=cost, time=t, lps=lps, encodes=encs)
    return out


def main():
    from scipy.stats import wilcoxon
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium"); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.tier, s, i, a.rules) for s in a.seeds for i in range(a.n)]
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(_job, jobs), 1):
            recs.append(r)
            print(f"[{k}/{len(jobs)}] {r['tier']} s{r['seed']}/{r['idx']} "
                  + " ".join(f"{q}={v['cost']:.3f}" for q, v in r["rules"].items()), flush=True)
    C = {q: np.array([r["rules"][q]["cost"] for r in recs]) for q in a.rules}
    best = np.min(np.stack(list(C.values())), 0)
    print(f"\n{a.tier}: {len(recs)} instances; gap to best rule per instance")
    for q in a.rules:
        print(f"  {q:12s} gap {100*np.mean((C[q]-best)/best):.2f}%  time {np.mean([r['rules'][q]['time'] for r in recs]):.2f}s"
              f"  LPs {np.mean([r['rules'][q]['lps'] for r in recs]):.0f}")
    cmp = []
    for x, y in [("head", "lp"), ("head_oracle", "head"), ("head_bound", "head"), ("lp_oracle", "lp"),
                 ("head_oracle", "lp_oracle")]:
        if x in C and y in C:
            d = (C[x] - C[y]) / C[y]
            p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
            cmp.append(dict(a=x, b=y, rel_pct=100 * float(d.mean()), better=int((d < -1e-12).sum()),
                            worse=int((d > 1e-12).sum()), p=p))
            print(f"  {x} vs {y}: {100*d.mean():+.2f}%  better {int((d<-1e-12).sum())} worse {int((d>1e-12).sum())}  p={p:.3g}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(records=recs, comparisons=cmp), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
