"""
Self-generated trajectory supervision for the dive controller (AggreVaTe /
LOLS style): does a controller that learns from its OWN continuations make
use of imagined states?

Earlier controllers were trained on completion costs under LP-dive
continuation, Q^{pi_LP}(s, a). Here each round:
  1. roll-in: the current controller dives (epsilon-greedy among its top 3);
     states are sampled along the dive (the controller's own distribution);
  2. at a sampled state, the controller's top-4 candidates are each fixed and
     the dive is FINISHED BY THE CONTROLLER ITSELF (greedy) + exact repair;
     label = final cover cost  ->  Q^{pi_controller}(s, a);
  3. the controller is retrained on all data so far (DAgger aggregation) with
     the cost-weighted pairwise loss, starting from the previous round.
Arms differ only in the controller's input (tools/controller_ablation.ARMS):
  copy+x       last real encoding + exact features            (no dynamics)
  imag+x       imagined state + exact features
  copy+imag+x  both                                            (I2A-style)
  copy+copy+x  same width, imagined replaced by copy           (capacity control)
Encoder and dynamics are frozen; refresh every 2 fixings, real LP candidates.
Each arm starts from its step-1 controller (results/controller_ablation/models_<tier>).

python tools/self_traj.py --tier easy --rounds 3 --states 1500 --out results/self_traj/easy
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.controller_ablation import ARMS, CKPT, DYN_CKPT, FRAC, Ctrl, _feats, _solver
from tools.imagined_dive import Head, _repair

HEAD_CC = "results/imagined_dive/head_cc.pt"
REFRESH, TOPK, SHORT = 2, 8, 4


class Diver:
    """Step-wise LP-assisted dive. Keeps both the copied and the imagined state,
    so every arm's controller can score the same step; `driver` decides moves."""

    def __init__(self, A, c, s, dyn, head, ctrls, track_imag=True):
        self.A, self.c, self.s, self.dyn, self.head, self.ctrls = A, c, s, dyn, head, ctrls
        self.track_imag = track_imag
        n = A.shape[1]
        self.st = dict(lo=np.zeros(n), basis=None, hc=None, zc=None, hi=None, zi=None, tok=None, since=0)
        self.time = {"model": 0.0}

    def snapshot(self):
        return dict(self.st, lo=self.st["lo"].copy())

    def restore(self, snap):
        self.st = dict(snap, lo=snap["lo"].copy())

    @torch.no_grad()
    def observe(self, arms):
        """Solve the LP; return (top, x_lp, {arm: (scores, inputs)}) or None when done."""
        st, A = self.st, self.A
        n = A.shape[1]
        r = self.s._lp_solve(st["lo"], np.ones(n), st["basis"])
        if not r.feasible or ((A @ st["lo"]) >= 1).all():
            return None
        st["basis"] = r.basis
        cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (st["lo"] < 0.5))
        if len(cand) == 0:
            st["lo"] = np.maximum(st["lo"], np.round(r.x))
            return None
        t0 = time.perf_counter()
        if st["hc"] is None or st["since"] >= REFRESH:
            st["hc"], st["zc"] = self.s._encode(r.sol, st["lo"], np.ones(n))
            st["hi"], st["zi"], st["tok"], st["since"] = st["hc"], st["zc"], None, 0
        ct = torch.as_tensor(cand)
        hp = int(cand[int(self.head(st["hc"][ct], st["zc"]).argmax())])
        order = cand[np.argsort(-r.x[cand], kind="stable")]
        top = np.array(list(dict.fromkeys(list(order[:TOPK]) + [hp])))
        t = torch.as_tensor(top)
        x = torch.tensor(_feats(A, self.c, st["lo"], r.x, top).astype(np.float32))
        src = {"copy": (st["hc"], st["zc"]), "imag": (st["hi"], st["zi"])}
        out = {}
        for arm in arms:
            srcs, _ = ARMS[arm]
            hs = [src[k][0][t].clone() for k in srcs]
            zs = [src[k][1].clone() for k in srcs]
            out[arm] = (self.ctrls[arm](hs, zs, x).numpy(), (hs, zs, x))
        self.time["model"] += time.perf_counter() - t0
        return top, r.x[top], out

    @torch.no_grad()
    def act(self, j):
        st = self.st
        if self.track_imag:
            t0 = time.perf_counter()
            st["zi"], st["hi"], st["tok"] = self.dyn.dynamics_step_full(st["zi"], st["hi"][j:j + 1], st["hi"], st["tok"], 1.0)
            self.time["model"] += time.perf_counter() - t0
        st["since"] += 1
        st["lo"][j] = 1.0

    def finish(self, arm, max_steps=400):
        for _ in range(max_steps):
            o = self.observe([arm])
            if o is None:
                break
            top, _, sc = o
            self.act(int(top[int(np.argmax(sc[arm][0]))]))
        return float(self.c @ _repair(self.A, self.c, self.st["lo"] > 0.5))


def _env(tier, seed, idx, dyn_ckpt):
    from tools.real_child_check import load_model
    from tools.run_benchmark import instance
    A, b, c = instance(tier, seed, idx); A = np.asarray(A, float)
    m = load_model(CKPT); dyn = load_model(dyn_ckpt) if dyn_ckpt else m
    s = _solver(m, A, b, c)
    head = Head(); head.load_state_dict(torch.load(HEAD_CC, map_location="cpu")); head.eval()
    return A, c, s, dyn, head


def _load_ctrl(arm, path):
    srcs, ux = ARMS[arm]
    m = Ctrl(len(srcs), ux); m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    return m


def _collect_job(job):
    torch.set_num_threads(1)
    tier, seed, idx, paths, per_dive, rseed = job
    A, c, s, dyn, head = _env(tier, seed, idx, DYN_CKPT)
    arms = list(paths)
    ctrls = {arm: _load_ctrl(arm, p) for arm, p in paths.items()}
    rng = np.random.default_rng(rseed)
    lead = arms[int(rng.integers(len(arms)))]
    d = Diver(A, c, s, dyn, head, ctrls)
    snaps = []
    for _ in range(400):                                   # shared roll-in with exploration
        o = d.observe(arms)
        if o is None:
            break
        top, xlp, sc = o
        snaps.append((d.snapshot(), top, sc))
        order = np.argsort(-sc[lead][0], kind="stable")
        u = rng.random()
        k = order[0] if u < 0.7 else (rng.choice(order[:4]) if u < 0.9 else int(np.argmax(xlp)))
        d.act(int(top[k]))
    rows = []
    if not snaps:
        return rows
    for t in rng.choice(len(snaps), min(per_dive, len(snaps)), replace=False):
        snap, top, sc = snaps[t]
        ks = list(dict.fromkeys(int(k) for arm in arms for k in np.argsort(-sc[arm][0], kind="stable")[:2]))
        row = dict(inst=f"{tier}_{seed}_{idx}", lead=lead, arms={})
        for arm in arms:                                   # each arm continues with itself
            F = []
            for k in ks:
                d.restore(snap); d.act(int(top[k])); F.append(d.finish(arm))
            hs, zs, x = sc[arm][1]
            row["arms"][arm] = dict(hs=[h[ks].half().numpy() for h in hs], zs=[z.half().numpy() for z in zs],
                                    x=x[ks].numpy(), F=np.array(F))
        rows.append(row)
    return rows


def _train(ctrl, rows, tr_inst, epochs=15, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(ctrl.parameters(), lr=5e-4, weight_decay=1e-4)
    T = lambda a: torch.tensor(np.asarray(a, np.float32))
    data = [r for r in rows if r["inst"] in tr_inst and np.ptp(r["F"]) > 1e-9]

    def loss(r):
        F = T(r["F"]); sc = ctrl([T(h) for h in r["hs"]], [T(z) for z in r["zs"]], T(r["x"]))
        w = (F[None, :] - F[:, None]).clamp_min(0) / F.min()
        return (w * torch.nn.functional.softplus(sc[None, :] - sc[:, None])).sum() / w.sum().clamp_min(1e-9)

    rng = np.random.default_rng(seed)
    ctrl.train()
    for _ in range(epochs):
        rng.shuffle(data)
        for k in range(0, len(data), 64):
            opt.zero_grad(); torch.stack([loss(r) for r in data[k:k + 64]]).mean().backward(); opt.step()
    ctrl.eval()
    return ctrl


def _dive_job(job):
    torch.set_num_threads(1)
    tier, seed, idx, paths = job
    A, c, s, dyn, head = _env(tier, seed, idx, DYN_CKPT)
    out = dict(seed=seed, idx=idx, rules={}, time={})
    from tools.controller_ablation import _dive
    t0 = time.perf_counter()
    out["rules"]["head"] = _dive(A, c, s, dyn, head, "head", {}, REFRESH)[0]
    out["time"]["head"] = time.perf_counter() - t0
    for tag, (arm, path) in paths.items():
        t0 = time.perf_counter()
        d = Diver(A, c, s, dyn, head, {arm: _load_ctrl(arm, path)}, track_imag=arm in ("imag+x", "copy+imag+x"))
        out["rules"][tag] = d.finish(arm)
        out["time"][tag] = time.perf_counter() - t0
    return out


def main():
    from scipy.stats import wilcoxon
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="easy"); ap.add_argument("--train_seed", type=int, default=1200)
    ap.add_argument("--n_train", type=int, default=100); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--states", type=int, default=2000); ap.add_argument("--per_dive", type=int, default=6)
    ap.add_argument("--arms", nargs="+", default=["copy+x", "imag+x", "copy+imag+x", "copy+copy+x"])
    ap.add_argument("--eval_seeds", type=int, nargs="+", default=list(range(740000, 740030)))
    ap.add_argument("--eval_n", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", required=True)
    ap.add_argument("--max_rounds", type=int, default=99, help="rounds to run in this call (resumable)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(vars(a), refresh=REFRESH, topk=TOPK, exploration="70% argmax / 20% top-4 uniform / 10% largest LP",
                   candidates="union of each arm's top 2", dyn=DYN_CKPT, encoder=CKPT, head=HEAD_CC),
              open(out / "config.json", "w"), indent=1)
    rng = np.random.default_rng(0)
    tr_inst = {f"{a.tier}_{a.train_seed}_{i}" for i in range(a.n_train)}   # evaluation seeds are disjoint
    cur = {arm: f"results/controller_ablation/models_{a.tier}/{arm}.pt" for arm in a.arms}
    data = {arm: [] for arm in a.arms}
    log = []

    def evaluate(tag, paths):
        jobs = [(a.tier, sd, i, paths) for sd in a.eval_seeds for i in range(a.eval_n)]
        with ProcessPoolExecutor(a.workers) as ex:
            recs = list(ex.map(_dive_job, jobs))
        C = {q: np.array([r["rules"][q] for r in recs]) for q in recs[0]["rules"]}
        best = np.min(np.stack(list(C.values())), 0)
        row = dict(tag=tag, gap={q: 100 * float(np.mean((C[q] - best) / best)) for q in C},
                   time={q: float(np.mean([r["time"][q] for r in recs])) for q in C}, cmp=[])
        print(f"== {tag}: " + "  ".join(f"{q} {row['gap'][q]:.2f}% ({row['time'][q]:.2f}s)" for q in C), flush=True)
        pairs = [("imag+x", "copy+x"), ("copy+imag+x", "copy+copy+x"), ("copy+x", "head"), ("imag+x", "head"),
                 ("copy+imag+x", "head")]
        for sfx in ("", "/B"):
            for x, y in pairs:
                xx, yy = x + sfx, (y + sfx if y != "head" else y)
                if xx in C and yy in C:
                    dl = (C[xx] - C[yy]) / C[yy]; p = float(wilcoxon(dl).pvalue) if np.any(dl) else 1.0
                    row["cmp"].append(dict(a=xx, b=yy, rel_pct=100 * float(dl.mean()),
                                           better=int((dl < -1e-12).sum()), worse=int((dl > 1e-12).sum()), p=p))
                    print(f"   {xx} vs {yy}: {100*dl.mean():+.2f}%  better {int((dl<-1e-12).sum())} worse {int((dl>1e-12).sum())}  p={p:.3g}", flush=True)
        log.append(row)
        json.dump(log, open(out / "log.json", "w"), indent=1)

    import pickle
    state_f = out / "state.pkl"
    first = 1
    if state_f.exists():                                   # resume after the last finished round
        stt = pickle.load(open(state_f, "rb"))
        cur, data, first = stt["cur"], stt["data"], stt["round"] + 1
        log = json.load(open(out / "log.json"))
        print(f"resuming at round {first}", flush=True)
    else:
        evaluate("round 0 (step-1 controllers)", {arm: (arm, p) for arm, p in cur.items()})
    n_dives = int(np.ceil(a.states / a.per_dive))
    for _ in range(1, first):
        rng.permutation(n_dives)                           # keep the instance order of an uninterrupted run
    for rd in range(first, min(a.rounds, first + a.max_rounds - 1) + 1):
        t0 = time.time()
        jobs = [(a.tier, a.train_seed, int(i % a.n_train), dict(cur), a.per_dive, rd * 1000003 + k)
                for k, i in enumerate(rng.permutation(n_dives) % a.n_train)]
        new = 0
        with ProcessPoolExecutor(a.workers) as ex:
            for rows in ex.map(_collect_job, jobs):
                for r in rows:
                    for arm in a.arms:
                        data[arm].append(dict(r["arms"][arm], inst=r["inst"]))
                new += len(rows)
        paths = {}
        for arm in a.arms:
            start = cur[arm]
            ca = _train(_load_ctrl(arm, start), data[arm], tr_inst, seed=rd)
            cb = _train(_load_ctrl(arm, start), data[arm], tr_inst, seed=100 + rd)
            pa, pb = out / f"{arm}_r{rd}_A.pt", out / f"{arm}_r{rd}_B.pt"
            torch.save(ca.state_dict(), pa); torch.save(cb.state_dict(), pb)
            cur[arm] = str(pa)
            paths[arm] = (arm, str(pa)); paths[arm + "/B"] = (arm, str(pb))
        print(f"round {rd}: {new} new shared states ({len(data[a.arms[0]])} total), {time.time()-t0:.0f}s", flush=True)
        evaluate(f"round {rd}", paths)
        pickle.dump(dict(cur=cur, data=data, round=rd), open(state_f, "wb"))


if __name__ == "__main__":
    main()
