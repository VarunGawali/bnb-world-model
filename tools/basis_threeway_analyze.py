"""Analysis for tools/basis_threeway.py.
python tools/basis_threeway_analyze.py results/latent_corr/basis_threeway.jsonl"""
import json, sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

MODES = ("cold", "legacy", "parent")


def _sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return spearmanr(a, b).correlation if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def main(paths):
    R = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    print(f"instances {[r['seed'] for r in R]} (n = {len(R)}); node limit {R[0]['node_limit']}; "
          f"thread violations {'none' if not any(r['thread_violations'] for r in R) else 'YES'}; "
          f"load1 {min(r['load1'] for r in R):.2f}–{max(r['load1'] for r in R):.2f}")

    print("\n== A. trajectory level (A-3, same node budget) ==")
    print("  mode     nodes   bound        LP iters    LP time s   wall s   installed/rejected")
    for m in MODES:
        T = [r["traj"][m] for r in R]
        bc = [t["basis_counts"] for t in T]
        print(f"  {m:7s} {np.mean([t['nodes'] for t in T]):6.0f}  {np.mean([t['bound'] for t in T]):10.4f}  "
              f"{np.mean([t['lp_iters'] for t in T]):11.0f}  {np.mean([t['lp_time'] for t in T]):9.2f}  "
              f"{np.mean([t['wall'] for t in T]):7.1f}   {sum(b['installed'] for b in bc)}/{sum(b['rejected'] for b in bc)}")
    for a, b in (("parent", "legacy"), ("parent", "cold"), ("legacy", "cold")):
        for key in ("lp_iters", "lp_time"):
            x = np.array([r["traj"][a][key] for r in R], float); y = np.array([r["traj"][b][key] for r in R], float)
            p = wilcoxon(x, y).pvalue if len(R) >= 5 and np.any(x != y) else float("nan")
            print(f"  {a} / {b} {key:8s}: ratio mean {np.mean(x / y):.3f} (range {np.min(x / y):.3f}–{np.max(x / y):.3f}), "
                  f"{a} lower on {int(np.sum(x < y))}/{len(R)}, Wilcoxon p {p:.4f}")
    d = [r["traj"]["parent"]["bound"] - r["traj"]["legacy"]["bound"] for r in R]
    print(f"  bound at budget, parent − legacy: mean {np.mean(d):+.4f} (parent higher {sum(x > 1e-9 for x in d)}, "
          f"lower {sum(x < -1e-9 for x in d)}, equal {sum(abs(x) <= 1e-9 for x in d)})")

    for seqname in ("parent", "legacy"):
        real = "P" if seqname == "parent" else "L"
        print(f"\n== B. replay of the {seqname}-mode node sequence ({real} reproduces it) ==")
        allit = {k: [] for k in "PLCQ"}; alls = {k: [] for k in "PLCQ"}
        objbad = {k: 0 for k in "LCQ"}; stbad = {k: 0 for k in "LCQ"}; nlp = 0
        for r in R:
            rp = r["replay"][seqname]["lp"]
            for k in "PLCQ":
                allit[k] += rp[k]["it"]; alls[k] += rp[k]["s"]
            for i in range(len(rp["P"]["obj"])):
                nlp += 1
                for k in "LCQ":
                    if rp[k]["st"][i] != rp["P"]["st"][i]:
                        stbad[k] += 1
                    elif rp["P"]["obj"][i] is not None and abs(rp[k]["obj"][i] - rp["P"]["obj"][i]) > 1e-6 * max(1, abs(rp["P"]["obj"][i])):
                        objbad[k] += 1
            traj_it = r["traj"][seqname]["lp_iters"]
            if sum(rp[real]["it"]) != traj_it:
                print(f"  note seed {r['seed']}: replay {real} iterations {sum(rp[real]['it'])} vs trajectory {traj_it}")
        print(f"  LPs {nlp}; status mismatches vs P: " + ", ".join(f"{k} {stbad[k]}" for k in "LCQ")
              + "; objective mismatches (> 1e-6 rel): " + ", ".join(f"{k} {objbad[k]}" for k in "LCQ"))
        for k, lab in (("P", "parent (persistent)"), ("L", "legacy (persistent)"), ("C", "cold"), ("Q", "probe (cleared + parent basis)")):
            print(f"  {lab:32s} iterations total {np.sum(allit[k]):9.0f} | median/LP {np.median(allit[k]):6.0f} | seconds {np.sum(alls[k]):7.2f}")
        fr = [r["replay"][seqname]["frac_vs_P"] for r in R]
        for k in "LCQ":
            print(f"  fractional set vs P, {k}: identical {np.mean([f[k]['identical'] for f in fr]):.1%}, "
                  f"mean Jaccard {np.mean([f[k]['mean_jaccard'] for f in fr]):.3f}")
        q, rr = np.array(allit["Q"], float), np.array(allit[real], float)
        print(f"  PROBE FIDELITY (Q vs real {real}): Spearman iterations {_sp(q, rr):.3f}, exact {np.mean(q == rr):.1%}, "
              f"median real/probe {np.median((rr + 1) / (q + 1)):.2f}; Spearman seconds {_sp(alls['Q'], alls[real]):.3f}")
        print(f"  iterations vs seconds (Spearman): P {_sp(allit['P'], alls['P']):.3f}, L {_sp(allit['L'], alls['L']):.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
