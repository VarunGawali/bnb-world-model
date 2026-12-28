"""Stage B screen. python tools/latent_corr_stageB_analyze.py results/latent_corr/stageB_dev.json"""
import json, sys, warnings

import numpy as np

warnings.filterwarnings("ignore")
SPECS = ["1", "2", "4", "8", "16", "a6"]
ARMS = ["A", "E", "B", "C", "R", "D"]
LABEL = {"A": "A fixed direct", "E": "E fixed+G", "B": "B recur copy+G", "C": "C pretrained dyn+G",
         "R": "R random dyn+G", "D": "D new trans+G"}


def main(path):
    R = sorted(json.load(open(path)), key=lambda r: r["seed"])
    pc = np.array([r["pc0"] for r in R]); fr = np.array([r["fresh"] for r in R])
    rec = lambda x: (pc.mean() - np.nanmean(x)) / (pc.mean() - fr.mean())

    def get(spec, arm, key, seeds=(0, 1, 2)):
        v = np.array([[(r["metrics"].get(f"{spec}|{arm}|{s}", {}).get(key) if r["metrics"].get(f"{spec}|{arm}|{s}", {}).get(key) is not None else np.nan)
                       for r in R] for s in seeds], dtype=float)
        return v.mean(0)

    print(f"instances {len(R)}; fresh SB regret {fr.mean():.3f}, PC-0 {pc.mean():.3f}")
    Tb = {}
    for spec in SPECS:
        n = int(np.mean([r["metrics"].get(f"{spec}|B|0", {}).get("n", 0) for r in R]))
        print(f"\n== horizon {spec} (targets/instance {n}) ==")
        print("  arm                 SBreg  recov [seeds]            top1   rho    logitErr  hMSE    |h|    |res|  max|logit|  ms/step")
        for arm in ARMS:
            reg = get(spec, arm, "reg"); Tb[(spec, arm)] = reg
            sr = [rec(get(spec, arm, "reg", (s,))) for s in range(3)]
            f = lambda k: np.nanmean(get(spec, arm, k))
            print(f"  {LABEL[arm]:19s} {np.nanmean(reg):.3f}  {rec(reg):+.2f} [{', '.join(f'{x:+.2f}' for x in sr)}]  "
                  f"{f('top1'):.3f}  {f('rho'):.3f}  {f('lerr'):.3f}     {f('hmse'):.4f}  {f('hnorm'):5.2f}  {f('res'):5.2f}  "
                  f"{f('lmax'):6.2f}      {f('ms'):.2f}")
    print("\n== Recovery by horizon (%) ==")
    print("  arm                 " + "  ".join(f"{s:>5s}" for s in SPECS))
    for arm in ARMS:
        print(f"  {LABEL[arm]:19s} " + "  ".join(f"{100*rec(Tb[(s, arm)]):5.0f}" for s in SPECS))

    print("\n== Screen (pre-registered thresholds) ==")
    ok = []
    for spec, thr in (("8", 0.70), ("a6", 0.60)):
        c = Tb[(spec, "C")]
        alts = {a: Tb[(spec, a)] for a in ("A", "B", "D", "E", "R")}
        best = min(alts, key=lambda a: np.nanmean(alts[a]))
        wins = int((alts[best] - c > 0).sum())
        c1 = rec(c) >= thr; c3 = rec(c) - rec(Tb[(spec, "B")]) >= 0.05; c4 = wins >= 8
        ok += [c1, c3, c4]
        dr = Tb[(spec, "R")] - c
        print(f"  {spec}: C {rec(c):+.2f} (≥{thr}: {c1}) | C − B {100*(rec(c)-rec(Tb[(spec,'B')])):+.1f} pp ({c3}) | "
              f"best alternative {LABEL[best]} {rec(alts[best]):+.2f}: C better on {wins}/10 ({c4}) | "
              f"C vs R: better on {int((dr > 0).sum())}/10, {100*(rec(c)-rec(Tb[(spec,'R')])):+.1f} pp")
    ms = np.nanmean(get("8", "C", "ms"))
    c5 = ms <= 21
    print(f"  C incremental cost {ms:.2f} ms/step (≤ 21: {c5})")
    print(f"  SCREEN PASSED: {all(ok) and c5}")


if __name__ == "__main__":
    main(sys.argv[1])
