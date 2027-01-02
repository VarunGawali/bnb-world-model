"""
Stage 3A inference benchmark: extra CPU cost per deep node of candidate
predictors that score A-3's top-3 (six hypothetical child transitions batched).

python tools/stage3_infer_bench.py --out results/stage3/infer_bench.json

Untrained weights (timing only). Inputs per candidate are A-3's deep-scorer
inputs (anchor h row 128 + anchor z 128 + 21 current-LP features = 277), which
A-3 has already built at the node, so the measured cost is the head alone plus
the top-3 gather, product and argmax.

Arms (matched hidden width H):
  B  direct product score       MLP 277 -> H -> H -> 1            (3 rows)
  C  direct two-gain (m, a)     MLP 277 -> H -> H -> 2            (3 rows)
  D  latent transition          enc 277 -> H (3 rows); s' = LN(s + T([s, e_d]))
                                T: 2H -> H -> H; decoder H -> H -> 1 (6 rows)
  D+ctx  D with a sibling context (mean of the 3 encodings) fed to T
  TF existing Transformer dynamics: dyn.step + var_dynamics per hypothetical
     action (6 calls) + policy on the candidate rows (reference only)
Backends: torch eager, torch.jit (traced), numpy.
"""
from bnb_wm.threads import limit, runtime_info, check
limit()
import argparse, json, os, time
from pathlib import Path

import numpy as np
from scipy.special import erf
import torch
import torch.nn as nn

D_IN, K = 277, 3


class Direct(nn.Module):
    def __init__(self, H, out):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(D_IN, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, out))

    def forward(self, x):                        # x: (3, 277)
        y = self.f(x)
        return torch.argmax(y[:, 0])            # B: score; C: magnitude m (product = exp(2m))


class Latent(nn.Module):
    def __init__(self, H, ctx=False):
        super().__init__()
        self.ctx = ctx
        self.enc = nn.Sequential(nn.Linear(D_IN, H), nn.GELU())
        self.act = nn.Parameter(torch.randn(2, H) * 0.1)
        self.T = nn.Sequential(nn.Linear((3 if ctx else 2) * H, H), nn.GELU(), nn.Linear(H, H))
        self.ln = nn.LayerNorm(H)
        self.dec = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, 1))

    def forward(self, x):
        s = self.enc(x)                                                   # (3, H)
        S = s.repeat_interleave(2, 0)                                     # (6, H)
        A = self.act.repeat(K, 1)                                         # (6, H)
        parts = [S, A] + ([s.mean(0, keepdim=True).expand(2 * K, -1)] if self.ctx else [])
        s2 = self.ln(S + self.T(torch.cat(parts, 1)))
        g = nn.functional.softplus(self.dec(s2)).view(K, 2)
        return torch.argmax(torch.log(g[:, 0] + 1e-6) + torch.log(g[:, 1] + 1e-6))


def np_params(mod):
    return [p.detach().numpy().astype(np.float32) for p in mod.parameters()]


def gelu(x):
    return 0.5 * x * (1 + erf(x * 0.7071067811865476))      # exact GELU, as torch


def np_direct(P, x):
    W1, b1, W2, b2, W3, b3 = P
    y = gelu(gelu(x @ W1.T + b1) @ W2.T + b2) @ W3.T + b3
    return int(np.argmax(y[:, 0]))


def np_latent(P, x, H, ctx):
    act, We, be, W1, b1, W2, b2, lw, lb, D1, d1, D2, d2 = P      # own parameter first
    s = gelu(x @ We.T + be)
    S = np.repeat(s, 2, 0)
    A = np.tile(act, (K, 1))
    parts = [S, A] + ([np.broadcast_to(s.mean(0, keepdims=True), (2 * K, H))] if ctx else [])
    u = S + gelu(np.concatenate(parts, 1) @ W1.T + b1) @ W2.T + b2
    mu, var = u.mean(1, keepdims=True), u.var(1, keepdims=True)
    s2 = (u - mu) / np.sqrt(var + 1e-5) * lw + lb
    g = np.logaddexp(0, gelu(s2 @ D1.T + d1) @ D2.T + d2).reshape(K, 2)
    return int(np.argmax(np.log(g[:, 0] + 1e-6) + np.log(g[:, 1] + 1e-6)))


def bench(fn, reps, warm=200):
    for _ in range(warm):
        fn()
    ts = np.empty(reps)
    for i in range(reps):
        t = time.perf_counter(); fn(); ts[i] = time.perf_counter() - t
    return {"median_ms": 1e3 * float(np.median(ts)), "p90_ms": 1e3 * float(np.percentile(ts, 90)),
            "mean_ms": 1e3 * float(ts.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--widths", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--n_cand", type=int, default=140, help="fractional candidates at the node (gather source)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = torch.randn(a.n_cand, D_IN)                 # A-3's inputs for all candidates (already built)
    logits = torch.randn(a.n_cand)
    Xn = X.numpy()
    out = {"threads": runtime_info(), "thread_violations": check(runtime_info()), "torch": torch.__version__,
           "load1_before": os.getloadavg()[0], "results": {}}

    def gather_t():
        return X[torch.topk(logits, K).indices]

    def gather_n():
        return Xn[np.argpartition(-logits.numpy(), K)[:K]]

    out["results"]["gather_top3_torch"] = bench(gather_t, a.reps)
    with torch.no_grad():
        for H in a.widths:
            arms = {"B": Direct(H, 1), "C": Direct(H, 2), "D": Latent(H), "D+ctx": Latent(H, True)}
            for name, m in arms.items():
                m.eval()
                x3 = gather_t()
                r = {"eager": bench(lambda: m(gather_t()), a.reps)}
                tm = torch.jit.trace(m, (x3,))
                tm = torch.jit.optimize_for_inference(torch.jit.freeze(tm)) if hasattr(torch.jit, "optimize_for_inference") else tm
                r["jit"] = bench(lambda: tm(gather_t()), a.reps)
                P = np_params(m)
                if name in ("B", "C"):
                    assert np_direct(P, x3.numpy()) == int(m(x3))
                    r["numpy"] = bench(lambda: np_direct(P, gather_n()), a.reps)
                else:
                    ctx = name == "D+ctx"
                    assert np_latent(P, x3.numpy(), H, ctx) == int(m(x3))
                    r["numpy"] = bench(lambda: np_latent(P, gather_n(), H, ctx), a.reps)
                r["params"] = int(sum(p.numel() for p in m.parameters()))
                out["results"][f"{name}_H{H}"] = r
                print(f"{name:6s} H={H:3d} params {r['params']:7d} | eager {r['eager']['median_ms']:.3f} ms"
                      f" | jit {r['jit']['median_ms']:.3f} | numpy {r['numpy']['median_ms']:.3f} (median)", flush=True)
        # reference: the existing Transformer dynamics of the v3 checkpoint
        try:
            from tools.real_child_check import load_model
            from tools.latent_prop_solver import CKPT
            model = load_model(CKPT); model.eval()
            dyn, pol = model.dynamics, model.policy
            h = torch.randn(a.n_cand, 128); z = torch.randn(1, 128)
            _, tok = dyn.step(z, h[0][None], None, 1.0)
            idx = torch.topk(logits, K).indices

            def tf():
                best = []
                for j in idx:
                    for d in (1.0, -1.0):
                        zc, _ = dyn.step(z, h[j][None], tok, d)
                        hv = dyn.var_dynamics(h[idx][None], zc, h[j][None])[0]
                        best.append(pol(hv, zc.expand(K, -1)).max())
                return int(torch.argmax(torch.stack(best)))
            out["results"]["TF_existing"] = {"eager": bench(tf, max(a.reps // 10, 200), warm=20)}
            print(f"TF existing Transformer, 6 steps: {out['results']['TF_existing']['eager']['median_ms']:.3f} ms (median)")
        except Exception as e:                       # reference only
            out["results"]["TF_existing"] = {"error": repr(e)}
            print("TF reference failed:", repr(e))
    out["load1_after"] = os.getloadavg()[0]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
