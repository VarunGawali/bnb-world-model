"""
Is planning learnable? Three CPU diagnostics on shared dive states (no training).

States: along a dive driven by the completion-cost head (head_cc, real encoding
every 2 fixings, copy in between) on development instances, `per_inst` states
are sampled; at each, the head's top-4 candidates a_1..a_4 (head order).

A  Continuation sensitivity -- each candidate is fixed and completed by
     det    deterministic LP diving (largest LP value) + exact repair
     rnd_k  randomised LP diving (uniform among the 3 largest), k = 0..R-1, with
            COMMON random numbers: the same seed k for every candidate
     head   the learned dive (head_cc, refresh 2)            (--no_head to skip)
   -> ranking agreement between policies, best-action stability, between- vs
      within-action variation, cross-policy regret.
B  Truncated rollout -- candidate fixed, then H real LP-dive steps (largest LP
   value), then greedy completion (cost / newly covered rows) + repair; H in
   {0,1,2,3,5,10}. Scored against the deterministic full LP completion (det).
C  Search vs planning (solution portfolio from the state, 4 completions each):
     alt     det completion of the 4 alternative first actions (= rollout)
     same    rnd_0..3 completions of the head's top-1 action only
     free    4 randomised LP dives from the state with no forced first action
   -> best of the 4 = how much of rollout's value is action choice vs diversity.

Each instance's record is appended to <out>/records.jsonl (resumable).
python tools/planning_diag.py collect --tier medium --seeds $(seq 750000 750014) --per_inst 10 --out results/planning_diag/medium_dev
python tools/planning_diag.py analyse --out results/planning_diag/medium_dev
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.imagined_dive import CKPT, FRAC, Head, _repair, _solver

HEAD_CC = "results/imagined_dive/head_cc.pt"
HORIZONS = [0, 1, 2, 3, 5, 10]
K = 4


def _cands(A, s, lo, basis):
    n = A.shape[1]
    r = s._lp_solve(lo, np.ones(n), basis)
    if not r.feasible or ((A @ lo) >= 1).all():
        return r, None
    cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < 0.5))
    return r, (cand if len(cand) else None)


def _lp_complete(A, c, s, lo, basis, rng=None, max_steps=None):
    """LP dive from `lo` (largest LP value, or uniform among top 3 with rng);
    max_steps None = to the end, then exact repair."""
    lo = lo.copy(); k = 0
    while max_steps is None or k < max_steps:
        r, cand = _cands(A, s, lo, basis)
        if cand is None:
            if r.feasible and not ((A @ lo) >= 1).all():
                lo = np.maximum(lo, np.round(r.x))
            break
        basis = r.basis
        order = cand[np.argsort(-r.x[cand], kind="stable")]
        lo[int(order[0] if rng is None else rng.choice(order[:3]))] = 1.0
        k += 1
    return float(c @ _repair(A, c, lo > 0.5)), lo, basis


def _head_complete(A, c, s, head, lo, basis, refresh=2):
    lo = lo.copy(); h = None; since = 0
    with torch.no_grad():
        for _ in range(400):
            r, cand = _cands(A, s, lo, basis)
            if cand is None:
                if r.feasible and not ((A @ lo) >= 1).all():
                    lo = np.maximum(lo, np.round(r.x))
                break
            basis = r.basis
            if h is None or since >= refresh:
                h, z = s._encode(r.sol, lo, np.ones(A.shape[1])); since = 0
            since += 1
            lo[int(cand[int(head(h[torch.as_tensor(cand)], z).argmax())])] = 1.0
    return float(c @ _repair(A, c, lo > 0.5))


def _job(job):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    torch.set_num_threads(1)
    tier, seed, idx, per_inst, R, use_head = job
    t_start = time.perf_counter()
    A, b, c = instance(tier, seed, idx); A = np.asarray(A, float)
    s = _solver(load_model(CKPT), A, b, c); n = A.shape[1]
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    # roll-in: the deployed learned dive; remember every state
    lo, basis, h, since, traj = np.zeros(n), None, None, 0, []
    with torch.no_grad():
        for _ in range(400):
            r, cand = _cands(A, s, lo, basis)
            if cand is None:
                break
            basis = r.basis
            if h is None or since >= 2:
                h, z = s._encode(r.sol, lo, np.ones(n)); since = 0
            since += 1
            sc = head(h[torch.as_tensor(cand)], z).numpy()
            order = cand[np.argsort(-sc, kind="stable")]
            if len(order) >= 2:
                traj.append((lo.copy(), basis, order[:K]))
            lo[int(order[0])] = 1.0
    picks = np.linspace(0, len(traj) - 1, min(per_inst, len(traj))).astype(int)
    states = []
    T = {"A_det": 0.0, "A_rnd": 0.0, "A_head": 0.0, "B": 0.0, "C": 0.0}
    for t in picks:
        lo0, b0, top = traj[t]
        st = dict(step=int(t), cands=[int(j) for j in top], det=[], rnd=[], head=[], trunc={str(H): [] for H in HORIZONS})
        for j in top:
            lj = lo0.copy(); lj[j] = 1.0
            t0 = time.perf_counter(); st["det"].append(_lp_complete(A, c, s, lj, b0)[0]); T["A_det"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            st["rnd"].append([_lp_complete(A, c, s, lj, b0, np.random.default_rng(1000 + k))[0] for k in range(R)])
            T["A_rnd"] += time.perf_counter() - t0
            if use_head:
                t0 = time.perf_counter(); st["head"].append(_head_complete(A, c, s, head, lj, b0)); T["A_head"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            for H in HORIZONS:
                st["trunc"][str(H)].append(_lp_complete(A, c, s, lj, b0, None, max_steps=H)[0])
            T["B"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        st["free"] = [_lp_complete(A, c, s, lo0, b0, np.random.default_rng(2000 + k))[0] for k in range(K)]
        T["C"] += time.perf_counter() - t0
        states.append(st)
    return dict(tier=tier, seed=seed, idx=idx, R=R, states=states, seconds=time.perf_counter() - t_start, time=T)


def collect(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / "records.jsonl"
    done = set()
    if f.exists():
        done = {(r["seed"], r["idx"]) for r in map(json.loads, open(f))}
    json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    jobs = [(a.tier, sd, i, a.per_inst, a.R, not a.no_head) for sd in a.seeds for i in range(a.n) if (sd, i) not in done]
    print(f"{len(jobs)} instances to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, rec in enumerate(ex.map(_job, jobs), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[{k}/{len(jobs)} {time.time()-t0:5.0f}s] s{rec['seed']}/{rec['idx']} {len(rec['states'])} states "
                  f"{rec['seconds']:.0f}s " + " ".join(f"{q}={v:.0f}s" for q, v in rec["time"].items()), flush=True)


def analyse(a):
    from scipy.stats import spearmanr, wilcoxon
    recs = [json.loads(l) for l in open(Path(a.out) / "records.jsonl")]
    rel = lambda v, ref: (np.asarray(v) - ref) / ref
    S = [(r["seed"], st) for r in recs for st in r["states"]]
    inst = np.array([s for s, _ in S])
    byi = lambda v: np.array([np.mean(np.asarray(v)[inst == u]) for u in sorted(set(inst))])
    rep = {"n_states": len(S), "n_inst": len(set(inst))}
    pol = {"det": lambda st: np.asarray(st["det"]), "rnd_mean": lambda st: np.mean(st["rnd"], 1)}
    for k in range(recs[0]["R"]):
        pol[f"rnd_{k}"] = (lambda kk: (lambda st: np.asarray(st["rnd"])[:, kk]))(k)
    if recs[0]["states"] and recs[0]["states"][0]["head"]:
        pol["head"] = lambda st: np.asarray(st["head"])
    # --- A: agreement / stability / cross-policy regret
    A_ = {}
    names = list(pol)
    for p in names:
        for q in names:
            if p >= q:
                continue
            rho, same, reg = [], [], []
            for _, st in S:
                u, v = pol[p](st), pol[q](st)
                rho.append(spearmanr(u, v)[0] if np.ptp(u) > 1e-9 and np.ptp(v) > 1e-9 else np.nan)
                same.append(float(np.argmin(u) == np.argmin(v)))
                reg.append(float((v[np.argmin(u)] - v.min()) / v.min()))
            A_[f"{p}~{q}"] = dict(spearman=float(np.nanmean(rho)), same_best=float(np.mean(same)), regret_pct=100 * float(np.mean(reg)))
    rep["A_agreement"] = A_
    # random-choice reference regret under each policy
    rep["A_random_choice_regret_pct"] = {p: 100 * float(np.mean([np.mean(rel(pol[p](st), pol[p](st).min())) for _, st in S])) for p in names}
    # variance decomposition (randomised continuations)
    between, within = [], []
    for _, st in S:
        X = np.asarray(st["rnd"]); m = X.mean()
        between.append(np.var(X.mean(1)) / m ** 2); within.append(np.mean(np.var(X, 1)) / m ** 2)
    rep["A_variance_rel"] = dict(between_action=float(np.mean(between)), within_action=float(np.mean(within)),
                                 ratio_between_over_within=float(np.mean(between) / max(np.mean(within), 1e-12)))
    # --- B: truncated rollout, judged by the deterministic full completion
    B_ = {}
    det_reg = lambda choice, st: (st["det"][choice] - min(st["det"])) / min(st["det"])
    base = [det_reg(0, st) for _, st in S]                          # head's top-1
    for H in HORIZONS:
        r_ = [det_reg(int(np.argmin(st["trunc"][str(H)])), st) for _, st in S]
        same = [float(np.argmin(st["trunc"][str(H)]) == np.argmin(st["det"])) for _, st in S]
        d = byi(np.array(r_) - np.array(base)); p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
        B_[str(H)] = dict(regret_pct=100 * float(np.mean(r_)), same_best_as_full=float(np.mean(same)),
                          recovered_share=float(1 - np.mean(r_) / max(np.mean(base), 1e-12)), p_vs_head=p)
    B_["head_top1"] = dict(regret_pct=100 * float(np.mean(base)))
    rep["B_truncated"] = B_
    # --- C: portfolio value from the state (best of 4), relative to the best of all
    C_ = {}
    best_all = [min(min(st["det"]), np.min(st["rnd"]), min(st["free"])) for _, st in S]
    port = {"alt (4 first actions, det)": lambda st: min(st["det"]),
            "same (top-1, 4 randomised)": lambda st: min(np.asarray(st["rnd"])[0, :K]),
            "free (4 randomised dives)": lambda st: min(st["free"]),
            "single (top-1, det)": lambda st: st["det"][0]}
    vals = {k: np.array([(f(st) - ba) / ba for (_, st), ba in zip(S, best_all)]) for k, f in port.items()}
    for k, v in vals.items():
        C_[k] = dict(gap_pct=100 * float(v.mean()))
    for x, y in [("alt (4 first actions, det)", "same (top-1, 4 randomised)"),
                 ("alt (4 first actions, det)", "free (4 randomised dives)")]:
        d = byi(vals[x] - vals[y]); C_[f"{x} - {y}"] = dict(diff_pct=100 * float(d.mean()), better=int((d < 0).sum()),
                                                            n=len(d), p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
    rep["C_portfolio"] = C_
    rep["seconds_per_state"] = {q: float(sum(r["time"][q] for r in recs) / len(S)) for q in recs[0]["time"]}
    json.dump(rep, open(Path(a.out) / "analysis.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--tier", default="medium"); c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--n", type=int, default=1); c.add_argument("--per_inst", type=int, default=10)
    c.add_argument("--R", type=int, default=4); c.add_argument("--no_head", action="store_true")
    c.add_argument("--workers", type=int, default=4); c.add_argument("--out", required=True)
    an = sp.add_parser("analyse"); an.add_argument("--out", required=True)
    a = ap.parse_args()
    {"collect": collect, "analyse": analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
