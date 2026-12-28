"""Stage A screen (results/latent_corr/multistep_preregistration.md).

python tools/latent_corr_multistep_analyze.py results/latent_corr/step2_stageA.json
"""
import json, sys, warnings

import numpy as np

warnings.filterwarnings("ignore")
SPECS = ["1", "2", "4", "8", "16", "a6"]
ARMS = ["copy", "dyn", "A", "E", "B", "C", "D"]
LABEL = {"copy": "copy (uncorr.)", "dyn": "dyn (uncorr.)", "A": "A fixed direct", "E": "E fixed+G",
         "B": "B recur copy+G", "C": "C recur dyn+G", "D": "D recur new T+G"}


def main(path):
    R = sorted(json.load(open(path)), key=lambda r: r["seed"])
    pc = np.array([r["pc0"] for r in R]); fr = np.array([r["fresh"] for r in R])
    rec = lambda x: (pc.mean() - np.nanmean(x)) / (pc.mean() - fr.mean())

    def get(spec, arm, key):
        seeds = [0] if arm in ("copy", "dyn") else [0, 1, 2]
        v = np.array([[r["metrics"].get(f"{spec}|{arm}|{s}", {}).get(key, np.nan) or np.nan for r in R]
                      for s in seeds], dtype=float)
        return v.mean(0)

    print(f"instances {len(R)}; fresh SB regret {fr.mean():.3f}, PC-0 {pc.mean():.3f}")
    T = {}
    for spec in SPECS:
        n = int(np.mean([r["metrics"].get(f"{spec}|B|0", {}).get("n", 0) for r in R]))
        nsb = int(np.sum([r["metrics"].get(f"{spec}|B|0", {}).get("nsb", 0) for r in R]))
        print(f"\n== horizon {spec} (targets/instance {n}, SB nodes {nsb}) ==")
        print("  arm               SBreg  recov   top1   rho    logitErr  hMSE")
        for arm in ARMS:
            reg = get(spec, arm, "reg"); T[(spec, arm)] = reg
            hm = get(spec, arm, "hmse")
            print(f"  {LABEL[arm]:17s} {np.nanmean(reg):.3f}  {rec(reg):+.2f}   {np.nanmean(get(spec, arm, 'top1')):.3f}  "
                  f"{np.nanmean(get(spec, arm, 'rho')):.3f}  {np.nanmean(get(spec, arm, 'lerr')):.3f}     "
                  f"{np.nanmean(hm):.4f}" if np.isfinite(np.nanmean(hm)) else
                  f"  {LABEL[arm]:17s} {np.nanmean(reg):.3f}  {rec(reg):+.2f}   {np.nanmean(get(spec, arm, 'top1')):.3f}  "
                  f"{np.nanmean(get(spec, arm, 'rho')):.3f}  {np.nanmean(get(spec, arm, 'lerr')):.3f}     -")

    print("\n== Recovery by horizon (summary) ==")
    print("  arm               " + "  ".join(f"{s:>5s}" for s in SPECS))
    for arm in ARMS:
        print(f"  {LABEL[arm]:17s} " + "  ".join(f"{100*rec(T[(s, arm)]):5.0f}" for s in SPECS))

    tm = {}
    for r in R:
        for k, v in r["timing"].items():
            tm.setdefault(k, []).append(v["ms_per_step"])
    print("\n== Cost (single thread, k = 8 sample; includes observation slicing, propagation, correction) ==")
    for k in ("B", "C", "D"):
        ms = np.mean(tm[k])
        print(f"  {LABEL[k]:17s} {ms:.2f} ms/step on candidate+path rows -> incremental ≈ {ms:.2f} ms/node, "
              f"lazy at k=8 ≈ {8*ms:.1f} ms/node")
    print("  memory: incremental keeps corrected rows per open node (candidates ≈ 140 × 128 fp32 ≈ 72 kB, "
          "or all 1,000 rows 512 kB); lazy keeps the anchor (shared) + path observations (≈ 36 kB/node).")

    print("\n== Screen ==")
    ok = []
    for spec in ("8", "a6"):
        c = T[(spec, "C")]; b = T[(spec, "B")]
        alts = {a: T[(spec, a)] for a in ("A", "B", "D", "E")}
        best = min(alts, key=lambda a: np.nanmean(alts[a]))
        wins = int((alts[best] - c > 0).sum())
        thr = 0.70 if spec == "8" else 0.60
        c1 = rec(c) >= thr; c3 = rec(c) - rec(b) >= 0.05; c4 = wins >= 8
        ok += [c1, c3, c4]
        print(f"  {spec}: C recovery {rec(c):+.2f} (≥{thr:.2f}: {c1}) | C − B {100*(rec(c)-rec(b)):+.1f} pp (≥5: {c3}) | "
              f"vs best alternative {LABEL[best]} ({rec(alts[best]):+.2f}): C better on {wins}/10 ({c4})")
    c5 = np.mean(tm["C"]) <= 21
    print(f"  cost C incremental {np.mean(tm['C']):.2f} ms/node (≤ 21: {c5})")
    print(f"  SCREEN PASSED: {all(ok) and c5}")


if __name__ == "__main__":
    main(sys.argv[1])
