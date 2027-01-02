"""
Where does the medium self-trajectory advantage come from? (CPU, uses the
pilot's saved shared data results/self_traj/medium_pilot/state.pkl)

Every row of the pilot has the same states and candidates for all arms, the
copied and imagined embeddings, exact features, and completion labels F from
each arm's OWN continuation. We retrain controllers with:

  inputs   copy | imag | copy+imag | copy+copy | copy+noise
           (noise: Gaussian with the per-dimension mean / std of the imagined
           embeddings, fresh at every call -- regularisation control)
  labels   F of copy+x | imag+x | copy+imag+x | copy+copy+x continuations
           (crossed supervision: information vs label quality)
  residual head_cc(copy) + correction(inputs), correction zero-initialised
           (can dynamics improve the existing best controller?)

and evaluate each in whole dives on 30 fresh medium instances against head_cc.

python tools/self_traj_ablate.py --out results/self_traj/ablate_medium
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.controller_ablation import Ctrl
from tools.self_traj import DYN_CKPT, REFRESH, Diver, _env

H = 128
SPECS = {"copy": ["c"], "imag": ["i"], "copy+imag": ["c", "i"], "copy+copy": ["c", "c"], "copy+noise": ["c", "n"]}
INIT = {"copy": "copy+x", "imag": "imag+x", "copy+imag": "copy+imag+x", "copy+copy": "copy+copy+x",
        "copy+noise": "copy+imag+x"}


class Wrap(torch.nn.Module):
    """Scores candidates from Diver's copy+imag+x inputs ([copy, imag], [zc, zi], x)."""

    def __init__(self, spec, ctrl, head=None, residual=False, noise=None):
        super().__init__()
        self.spec, self.ctrl, self.head, self.residual = spec, ctrl, head, residual
        self.noise = noise                                  # (mu_h, sd_h, mu_z, sd_z)

    def forward(self, hs, zs, x):
        (hc, hi), (zc, zi) = hs, zs
        src = {"c": (hc, zc), "i": (hi, zi)}
        if "n" in SPECS[self.spec]:
            mh, sh, mz, sz = self.noise
            src["n"] = (mh + sh * torch.randn_like(hc), mz + sz * torch.randn_like(zc))
        k = SPECS[self.spec]
        out = self.ctrl([src[q][0] for q in k], [src[q][1] for q in k], x)
        if self.residual:
            out = self.head(hc, zc) + out
        return out


def _rows(path):
    st = pickle.load(open(path, "rb"))
    d = st["data"]
    base = d["copy+imag+x"]
    rows = []
    for i, r in enumerate(base):
        rows.append(dict(hc=r["hs"][0], hi=r["hs"][1], zc=r["zs"][0], zi=r["zs"][1], x=r["x"], inst=r["inst"],
                         F={arm: np.asarray(d[arm][i]["F"]) for arm in d}))
        assert all(len(d[arm][i]["F"]) == len(r["F"]) for arm in d)
    return rows


def _noise_stats(rows):
    h = np.concatenate([r["hi"].astype(np.float32) for r in rows]); z = np.concatenate([r["zi"].astype(np.float32) for r in rows])
    T = lambda a: torch.tensor(a)
    return T(h.mean(0)), T(h.std(0)), T(z.mean(0)), T(z.std(0))


def _train(spec, label, rows, noise, head, residual, seed, epochs=15):
    torch.manual_seed(seed)
    k = SPECS[spec]
    ctrl = Ctrl(len(k), True)
    if residual:
        torch.nn.init.zeros_(ctrl.net[-1].weight); torch.nn.init.zeros_(ctrl.net[-1].bias)
    else:
        ctrl.load_state_dict(torch.load(f"results/controller_ablation/models_medium/{INIT[spec]}.pt", map_location="cpu"))
    w = Wrap(spec, ctrl, head, residual, noise)
    opt = torch.optim.AdamW(ctrl.parameters(), lr=5e-4, weight_decay=1e-4)
    T = lambda a: torch.tensor(np.asarray(a, np.float32))
    data = [r for r in rows if np.ptp(r["F"][label]) > 1e-9]
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        rng.shuffle(data)
        for b in range(0, len(data), 64):
            opt.zero_grad()
            ls = []
            for r in data[b:b + 64]:
                F = T(r["F"][label])
                sc = w([T(r["hc"]), T(r["hi"])], [T(r["zc"]), T(r["zi"])], T(r["x"]))
                ww = (F[None, :] - F[:, None]).clamp_min(0) / F.min()
                ls.append((ww * torch.nn.functional.softplus(sc[None, :] - sc[:, None])).sum() / ww.sum().clamp_min(1e-9))
            torch.stack(ls).mean().backward(); opt.step()
    return ctrl


def _dive_job(job):
    torch.set_num_threads(1)
    seed, idx, models, noise = job
    A, c, s, dyn, head = _env("medium", seed, idx, DYN_CKPT)
    from tools.controller_ablation import _dive
    out = dict(seed=seed, rules={}, time={})
    t0 = time.perf_counter()
    out["rules"]["head"] = _dive(A, c, s, dyn, head, "head", {}, REFRESH)[0]; out["time"]["head"] = time.perf_counter() - t0
    for tag, (spec, path, residual) in models.items():
        k = SPECS[spec]
        ctrl = Ctrl(len(k), True); ctrl.load_state_dict(torch.load(path, map_location="cpu")); ctrl.eval()
        torch.manual_seed(seed)
        w = Wrap(spec, ctrl, head, residual, noise).eval()
        t0 = time.perf_counter()
        d = Diver(A, c, s, dyn, head, {"copy+imag+x": w}, track_imag="i" in k)
        out["rules"][tag] = d.finish("copy+imag+x"); out["time"][tag] = time.perf_counter() - t0
    return out


def main():
    from scipy.stats import wilcoxon
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="results/self_traj/medium_pilot/state.pkl")
    ap.add_argument("--eval_seeds", type=int, nargs="+", default=list(range(740100, 740130)))
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = _rows(a.state)
    noise = _noise_stats(rows)
    from tools.imagined_dive import Head
    head = Head(); head.load_state_dict(torch.load("results/imagined_dive/head_cc.pt", map_location="cpu")); head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    labels = ["copy+x", "imag+x", "copy+imag+x", "copy+copy+x"]
    jobs = [(sp, lb, False) for sp in SPECS for lb in labels] + \
           [(sp, lb, True) for sp in ("copy", "imag", "copy+imag", "copy+copy") for lb in ("copy+x", "imag+x")]
    models = {}
    t0 = time.time()
    for sp, lb, res in jobs:
        tag = f"{'res:' if res else ''}{sp} <- {lb}"
        ctrl = _train(sp, lb, rows, noise, head, res, a.seed)
        pth = out / (tag.replace(" <- ", "__").replace(":", "_").replace("+", "p") + ".pt")
        torch.save(ctrl.state_dict(), pth)
        models[tag] = (sp, str(pth), res)
    print(f"trained {len(models)} controllers on {len(rows)} shared states ({time.time()-t0:.0f}s)", flush=True)
    ev = [(sd, 0, models, noise) for sd in a.eval_seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_dive_job, ev))
    C = {q: np.array([r["rules"][q] for r in recs]) for q in recs[0]["rules"]}
    hd = C["head"]
    res = {}
    print(f"{'controller (inputs <- labels)':34s} {'vs head':>8s} {'b/w':>7s} {'p':>7s}  time")
    for q in C:
        if q == "head":
            continue
        dl = (C[q] - hd) / hd; p = float(wilcoxon(dl).pvalue) if np.any(dl) else 1.0
        res[q] = dict(vs_head_pct=100 * float(dl.mean()), better=int((dl < -1e-12).sum()), worse=int((dl > 1e-12).sum()),
                      p=p, time=float(np.mean([r["time"][q] for r in recs])))
        print(f"{q:34s} {100*dl.mean():+7.2f}% {res[q]['better']:3d}/{res[q]['worse']:<3d} {p:7.3g}  {res[q]['time']:.2f}s")
    pairs = []
    for lb in labels:
        pairs += [(f"imag <- {lb}", f"copy <- {lb}"), (f"copy+imag <- {lb}", f"copy+copy <- {lb}"),
                  (f"copy+imag <- {lb}", f"copy+noise <- {lb}")]
    for lb in ("copy+x", "imag+x"):
        pairs += [(f"res:imag <- {lb}", f"res:copy <- {lb}"), (f"res:copy+imag <- {lb}", f"res:copy+copy <- {lb}")]
    cmp = []
    print("matched comparisons:")
    for x, y in pairs:
        dl = (C[x] - C[y]) / C[y]; p = float(wilcoxon(dl).pvalue) if np.any(dl) else 1.0
        cmp.append(dict(a=x, b=y, rel_pct=100 * float(dl.mean()), better=int((dl < -1e-12).sum()), worse=int((dl > 1e-12).sum()), p=p))
        print(f"  {x:28s} vs {y:28s} {100*dl.mean():+6.2f}%  {int((dl<-1e-12).sum())}/{int((dl>1e-12).sum())}  p={p:.3g}")
    json.dump(dict(n_states=len(rows), eval_seeds=a.eval_seeds, vs_head=res, comparisons=cmp, records=recs),
              open(out / "results.json", "w"), indent=1)
    print("->", out / "results.json")


if __name__ == "__main__":
    main()
