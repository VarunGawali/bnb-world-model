"""
child_outcomes.py — train branch-scoring heads on REAL child outcomes.

Frozen encoder + dynamics from one checkpoint; small new heads are trained on
log(1 + subtree work) of each child (nodes with LP < optimum under
most-fractional branching, optimum as cutoff; 0 for an infeasible child).

  collect   sample parent nodes by random dives on held-out instances; for the
            MF-blend top-k shortlist record, per candidate and direction:
            parent latent z_p, candidate embedding h_v, real child latent and
            embeddings (re-encoded after solving the child LP), imagined child
            latent and embeddings (dynamics), child work, LP gain, policy score
  train     fit three heads on the collected training split:
              D        f(z_p, h_v, dir)                (direct, no dynamics)
              C        g(z_c, h_c[v], mean h_c)        (child-state head)
            C is evaluated on real children (C-real) and on imagined children
            (C-imag); candidate score = -(pred_down + pred_up)
  eval      regret in summed child work vs. the best shortlisted candidate,
            alongside policy, most-fractional and the strong-branching oracle

    PYTHONPATH=. python tools/child_outcomes.py collect --seeds 10 11 --n_instances 6 \
        --out results/child_outcomes/train_a.pt
    PYTHONPATH=. python tools/child_outcomes.py train --train results/child_outcomes/train_*.pt \
        --test results/child_outcomes/test.pt --out results/child_outcomes/heads
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-6


# ------------------------------------------------------------------ collect
def collect(a):
    from tools.run_benchmark import instance
    from tools.cut_opportunity import scip_reference
    from tools.real_child_check import load_model, subtree_nodes
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver
    from bnb_wm.solver.config import SolverConfig
    from bnb_wm.solver.lp_backend import LPBackend
    import highspy

    torch.set_num_threads(a.threads)
    model = load_model(a.checkpoint)
    cfg = SolverConfig(branch_mode="rollout", mf_blend_alpha=0.2, lookahead_k=a.k,
                       lookahead_depth=1, size_weight=1.0, cut_mode="none")
    rng = np.random.default_rng(a.seed)
    items, t0 = [], time.perf_counter()
    for seed in a.seeds:
        for idx in range(a.n_instances):
            A, b, c = instance(a.tier, seed, idx)
            opt, is_opt = scip_reference(A, b, c, a.ref_time)
            if not is_opt:
                continue
            s = NeuralBnBSolver(model, torch.device("cpu"), cfg)
            s._A, s._b, s._c = A, b, c
            s._m0, s._n = A.shape
            s._reset_instance_state()
            s._lp_init()
            lp_out = LPBackend(highspy, A, b, c)
            n = A.shape[1]
            parents = []
            for _ in range(a.dives):
                vlb, vub = np.zeros(n), np.ones(n)
                for depth in range(a.max_depth + 1):
                    r = s._lp_solve(vlb, vub, None)
                    if not r.feasible or r.obj >= opt - EPS:
                        break
                    frac = np.abs(r.x - np.round(r.x))
                    if frac.max() < 1e-6:
                        break
                    if depth >= a.min_depth and rng.random() < a.keep_prob:
                        parents.append((vlb.copy(), vub.copy(), depth))
                    j = int(np.argmax(frac))
                    if rng.random() < 0.5:
                        vub[j] = 0.0
                    else:
                        vlb[j] = 1.0
            rng.shuffle(parents)
            for vlb, vub, depth in parents[: a.parents_per_instance]:
                r = s._lp_solve(vlb, vub, None)
                x = r.x
                frac = np.abs(x - np.round(x))
                frac_idx = np.flatnonzero(frac > 1e-4)
                if len(frac_idx) < 2:
                    continue
                with torch.no_grad():
                    h, z = s._encode(r.sol, vlb, vub)
                    sc = s._policy_scores(h, z, x).cpu().numpy()
                    pol = model.policy_scores(h, z, torch.zeros(n, dtype=torch.long))
                order = frac_idx[np.argsort(-sc[frac_idx])]
                cands = [int(v) for v in order[: a.k]]
                rec = {"seed": seed, "idx": idx, "depth": depth, "cands": cands,
                       "z_p": z[0].clone(), "h_v": h[cands].clone(),
                       "policy": torch.tensor([float(pol[v]) for v in cands]),
                       "mf": torch.tensor([float(frac[v]) for v in cands]),
                       "work": torch.zeros(len(cands), 2), "gain": torch.zeros(len(cands), 2),
                       "infeasible": torch.zeros(len(cands), 2, dtype=torch.bool),
                       "censored": torch.zeros(len(cands), 2, dtype=torch.bool),
                       "zc_real": torch.zeros(len(cands), 2, z.size(1)),
                       "hc_real": torch.zeros(len(cands), 2, 2, z.size(1)),
                       "zc_imag": torch.zeros(len(cands), 2, z.size(1)),
                       "hc_imag": torch.zeros(len(cands), 2, 2, z.size(1))}
                for ci, v in enumerate(cands):
                    for di, d in enumerate((-1.0, 1.0)):          # 0 = down, 1 = up
                        l2, u2 = vlb.copy(), vub.copy()
                        if d < 0:
                            u2[v] = 0.0
                        else:
                            l2[v] = 1.0
                        cr = lp_out.solve(l2, u2, r.basis)
                        with torch.no_grad():
                            zi, hi, _ = model.dynamics_step_full(z, h[v:v + 1], h, None, d)
                        rec["zc_imag"][ci, di] = zi[0]
                        rec["hc_imag"][ci, di, 0] = hi[v]
                        rec["hc_imag"][ci, di, 1] = hi.mean(0)
                        if not cr.feasible:
                            rec["infeasible"][ci, di] = True
                            rec["gain"][ci, di] = opt - r.obj
                            continue
                        rec["gain"][ci, di] = max(cr.obj - r.obj, 0.0)
                        cnt, cz = subtree_nodes(lp_out, l2, u2, opt, a.node_cap, cr.basis)
                        rec["work"][ci, di] = cnt
                        rec["censored"][ci, di] = cz
                        with torch.no_grad():
                            hcr, zcr = s._encode(cr.sol, l2, u2)
                        rec["zc_real"][ci, di] = zcr[0]
                        rec["hc_real"][ci, di, 0] = hcr[v]
                        rec["hc_real"][ci, di, 1] = hcr.mean(0)
                items.append(rec)
            print(f"seed {seed} inst {idx}: {len(items)} parents total "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"args": vars(a), "items": items}, out)
    print(f"saved {len(items)} parents to {out}")


# ------------------------------------------------------------------ heads
class Head(nn.Module):
    def __init__(self, d_in, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def features(items, kind):
    """Rows of (features, target) for every (parent, candidate, direction)."""
    X, y = [], []
    for it in items:
        K = len(it["cands"])
        for ci in range(K):
            for di, d in enumerate((-1.0, 1.0)):
                if kind == "D":
                    f = torch.cat([it["z_p"], it["h_v"][ci], torch.tensor([d])])
                elif kind == "C_real":
                    if it["infeasible"][ci, di]:
                        continue            # closed child: work 0, no LP state
                    f = torch.cat([it["zc_real"][ci, di], it["hc_real"][ci, di].reshape(-1)])
                else:  # C_imag uses imagined states (deployable without LPs)
                    f = torch.cat([it["zc_imag"][ci, di], it["hc_imag"][ci, di].reshape(-1)])
                X.append(f)
                y.append(float(np.log1p(it["work"][ci, di].item())))
    return torch.stack(X), torch.tensor(y)


def fit(X, y, Xv, yv, epochs=300, lr=1e-3, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = Head(X.size(1))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            bi = perm[i:i + 256]
            loss = nn.functional.huber_loss(m((X[bi] - mu) / sd), y[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = nn.functional.huber_loss(m((Xv - mu) / sd), yv).item()
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m, mu, sd, best


def predict_items(items, head, mu, sd, kind):
    """Predicted log-work per (candidate, direction); infeasible children -> 0
    when the head needs a real child state (C_real)."""
    out = []
    for it in items:
        K = len(it["cands"])
        P = torch.zeros(K, 2)
        for ci in range(K):
            for di, d in enumerate((-1.0, 1.0)):
                if kind == "D":
                    f = torch.cat([it["z_p"], it["h_v"][ci], torch.tensor([d])])
                elif kind == "C_real":
                    if it["infeasible"][ci, di]:
                        continue
                    f = torch.cat([it["zc_real"][ci, di], it["hc_real"][ci, di].reshape(-1)])
                else:
                    f = torch.cat([it["zc_imag"][ci, di], it["hc_imag"][ci, di].reshape(-1)])
                with torch.no_grad():
                    P[ci, di] = head(((f - mu) / sd).unsqueeze(0))[0]
        out.append(P)
    return out


def regret_table(items, methods):
    rows = {}
    for name, scores in methods.items():
        reg, hit = [], []
        for it, sc in zip(items, scores):
            w = it["work"].sum(1).numpy()
            pick = int(np.argmax(np.asarray(sc)))
            reg.append(w[pick] - w.min())
            hit.append(w[pick] <= w.min())
        rows[name] = (np.array(reg), float(np.mean(hit)))
    return rows


def train(a):
    tr = [it for f in sorted({p for g in a.train for p in glob.glob(g)})
          for it in torch.load(f, weights_only=False)["items"]]
    te = torch.load(a.test, weights_only=False)["items"]
    # validation = last 20% of training instances (by seed, idx), split by instance
    keys = sorted({(it["seed"], it["idx"]) for it in tr})
    val_keys = set(keys[int(0.8 * len(keys)):])
    va = [it for it in tr if (it["seed"], it["idx"]) in val_keys]
    tr = [it for it in tr if (it["seed"], it["idx"]) not in val_keys]
    print(f"train {len(tr)} parents, val {len(va)}, test {len(te)}")
    heads, log = {}, {}
    for kind in ("D", "C_real"):
        X, y = features(tr, kind)
        Xv, yv = features(va, kind)
        heads[kind] = fit(X, y, Xv, yv)
        log[kind] = {"train_rows": len(X), "val_huber": heads[kind][3]}
        print(kind, log[kind])
    # C is trained on real children; applied to imagined children as C_imag
    methods = {
        "most_fractional": [it["mf"].numpy() for it in te],
        "policy": [it["policy"].numpy() for it in te],
        "sb_oracle": [(it["gain"][:, 0].clamp(min=1e-6) * it["gain"][:, 1].clamp(min=1e-6)).numpy()
                      for it in te],
    }
    for name, kind, src in (("D_direct", "D", "D"), ("C_real", "C_real", "C_real"),
                            ("C_imag", "C_real", "C_imag")):
        m, mu, sd, _ = heads[kind]
        P = predict_items(te, m, mu, sd, src)
        methods[name] = [(-p.expm1().clamp(min=0).sum(1)).numpy() for p in P]
    rows = regret_table(te, methods)
    rng = np.random.default_rng(0)
    lines = [f"test: {len(te)} parent nodes; regret = summed child work of pick - best in shortlist",
             f"{'method':16s} {'mean regret':>12s} {'median':>8s} {'work-best':>10s} {'vs policy (95% CI)':>24s}"]
    base = rows["policy"][0]
    for name, (reg, hit) in rows.items():
        d = reg - base
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        lines.append(f"{name:16s} {reg.mean():12.1f} {np.median(reg):8.1f} {100*hit:9.0f}% "
                     f"{d.mean():+8.1f} [{lo:+.1f}, {hi:+.1f}]")
    s = "\n".join(lines)
    print(s)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: {"state": v[0].state_dict(), "mu": v[1], "sd": v[2]} for k, v in heads.items()},
               out / "heads.pt")
    (out / "summary.md").write_text(f"```\n{s}\n```\n\n{json.dumps(log, indent=1)}\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", default="checkpoints/highs_retrain/phase3_best.pt")
    c.add_argument("--tier", default="easy")
    c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--n_instances", type=int, default=6)
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--dives", type=int, default=8)
    c.add_argument("--min_depth", type=int, default=2)
    c.add_argument("--max_depth", type=int, default=14)
    c.add_argument("--keep_prob", type=float, default=0.35)
    c.add_argument("--parents_per_instance", type=int, default=8)
    c.add_argument("--node_cap", type=int, default=1500)
    c.add_argument("--ref_time", type=float, default=60.0)
    c.add_argument("--threads", type=int, default=1)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--test", required=True)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else train(a)


if __name__ == "__main__":
    main()
