"""
Can a child-value model eliminate unpromising candidates? (offline, no training)

Uses the held-out states of tools/child_value.py (same instance split) and the
saved seed-0 models. Each state has the head's top-4 children with exact
completion costs F. For every selector we keep 2 candidates, "complete" both
(cost = min F over the kept pair) and report:
  recall@2         kept pair contains the best of the 4
  best-of-2 regret (min F kept - min F all) / min F all
  worst rejected   the most expensive candidate is not kept
  by confidence    best-of-2 regret in states split by the model's score gap
                   between 2nd and 3rd candidate (terciles)
Selectors: random pair (exact expectation), head top-2 (shortlist order),
parent / real / imag / ctrl models.

python tools/elimination_check.py --tier medium
"""
import argparse, json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from tools.child_value import V, VIEWS


def main():
    from scipy.stats import wilcoxon
    ap = argparse.ArgumentParser(); ap.add_argument("--tier", default="medium"); a = ap.parse_args()
    d = np.load(f"checkpoints/child_{a.tier}.npz", allow_pickle=True)
    F, I = d["F"], d["inst"]
    insts = sorted(set(I)); rng = np.random.default_rng(0)
    val = set(rng.choice(insts, max(1, len(insts) // 4), replace=False))     # same split as child_value.train
    va = [i for i, x in enumerate(I) if x in val and len(F[i]) == 4]
    models = {}
    for v in VIEWS:
        sd = torch.load(f"results/child_value/{a.tier}/{v}.pt", map_location="cpu")
        m = V(sd["net.0.weight"].shape[1]); m.load_state_dict(sd); m.eval(); models[v] = m
    res, gaps = {}, {}
    for name in ["random", "head"] + VIEWS:
        rec, reg, rej, gap = [], [], [], []
        for i in va:
            f = np.asarray(F[i], float); fmin = f.min(); worst = int(np.argmax(f))
            if name == "random":
                pairs = list(combinations(range(4), 2))
                rec.append(np.mean([f[list(p)].min() <= fmin + 1e-9 for p in pairs]))
                reg.append(np.mean([(f[list(p)].min() - fmin) / fmin for p in pairs]))
                rej.append(np.mean([worst not in p for p in pairs])); gap.append(0.0)
                continue
            if name == "head":
                keep, g = [0, 1], 0.0
            else:
                with torch.no_grad():
                    s = models[name](torch.tensor(np.asarray(d[name][i], np.float32))).numpy()
                o = np.argsort(-s, kind="stable"); keep = list(o[:2]); g = float(s[o[1]] - s[o[2]])
            rec.append(float(f[keep].min() <= fmin + 1e-9)); reg.append((f[keep].min() - fmin) / fmin)
            rej.append(float(worst not in keep)); gap.append(g)
        res[name] = dict(rec=np.array(rec), reg=np.array(reg), rej=np.array(rej)); gaps[name] = np.array(gap)
    full_gain = np.mean([np.mean((np.asarray(F[i]) - np.min(F[i])) / np.min(F[i])) for i in va])
    print(f"{a.tier}: {len(va)} held-out states, {len(val)} instances; regret of a random single pick {100*full_gain:.2f}%")
    print(f"{'selector':8s} {'recall@2':>9s} {'best-of-2 regret':>17s} {'worst rejected':>15s}")
    for k, r in res.items():
        print(f"{k:8s} {r['rec'].mean():9.3f} {100*r['reg'].mean():16.3f}% {r['rej'].mean():15.3f}")
    vin = np.array([I[i] for i in va])
    bi = lambda v: np.array([v[vin == u].mean() for u in sorted(set(vin))])
    cmp = []
    for x, y in [("imag", "ctrl"), ("imag", "parent"), ("imag", "head"), ("real", "parent"), ("real", "head"),
                 ("imag", "random"), ("head", "random")]:
        dl = bi(res[x]["reg"]) - bi(res[y]["reg"]); p = float(wilcoxon(dl).pvalue) if np.any(dl) else 1.0
        cmp.append(dict(a=x, b=y, diff_pct=100 * float(dl.mean()), better=int((dl < 0).sum()), n=len(dl), p=p))
        print(f"  best-of-2 regret {x} - {y}: {100*dl.mean():+.3f} pt  better {int((dl<0).sum())}/{len(dl)} instances  p={p:.3g}")
    conf = {}
    for k in VIEWS:
        q = np.quantile(gaps[k], [1/3, 2/3]); t = np.digitize(gaps[k], q)
        conf[k] = [100 * float(res[k]["reg"][t == j].mean()) for j in range(3)]
        print(f"  {k:6s} best-of-2 regret by score-gap tercile (low→high confidence): "
              + " ".join(f"{x:.3f}%" for x in conf[k]))
    out = Path(f"results/child_value/elimination_{a.tier}.json")
    json.dump(dict(n_states=len(va), n_inst=len(val),
                   selectors={k: dict(recall2=float(r["rec"].mean()), regret2_pct=100 * float(r["reg"].mean()),
                                      worst_rejected=float(r["rej"].mean())) for k, r in res.items()},
                   comparisons=cmp, confidence_terciles=conf), open(out, "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
