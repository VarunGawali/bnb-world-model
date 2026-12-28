"""Screen for CPU test 4 step 1 (results/latent_corr/preregistration.md).

python tools/latent_corr_analyze.py results/latent_corr/step1.json
"""
import json, sys

import numpy as np


def main(path):
    R = json.load(open(path))
    seeds = sorted(R["refs"]["fresh"], key=int)
    pc = np.array([R["refs"]["pc0"]["reg"][s] for s in seeds])
    fr = np.array([R["refs"]["fresh"][s][2] for s in seeds])
    rec = lambda x: (pc.mean() - np.nanmean(x)) / (pc.mean() - fr.mean())

    def arm(name, key="dev"):
        a = R["arms"][name]["seeds"]
        reg = np.array([[ps[key][s][2] for s in seeds] for ps in a]).mean(0)
        agr = np.array([[ps[key][s][0] for s in seeds] for ps in a]).mean(0)
        le = np.array([[ps[key][s][1] for s in seeds] for ps in a]).mean(0)
        seedrec = [rec(np.array([ps[key][s][2] for s in seeds])) for ps in a]
        return reg, agr, le, seedrec

    print(f"dev instances {len(seeds)}; SB nodes per instance {[R['joined'][s][0] for s in seeds]}")
    print(f"references: fresh SB regret {fr.mean():.3f} | PC-0 {pc.mean():.3f}")
    print("\n arm                 SBregret  recovery [per training seed]      top1(d>=7)  logitErr  head ms")
    for k in ("copy", "dyn"):
        reg = np.array([R["refs"][k][s][2] for s in seeds]); agr = np.array([R["refs"][k][s][0] for s in seeds])
        le = np.array([R["refs"][k][s][1] for s in seeds])
        print(f" {k + ' (uncorrected)':20s} {reg.mean():.3f}     {rec(reg):+.2f}                              {agr.mean():.3f}       {le.mean():.3f}")
    rows = {}
    for name, v in R["arms"].items():
        reg, agr, le, sr = arm(name)
        rows[name] = reg
        print(f" {name:20s} {reg.mean():.3f}     {rec(reg):+.2f} [{', '.join(f'{x:+.2f}' for x in sr)}]   "
              f"{agr.mean():.3f}       {le.mean():.3f}     {v['head_ms']:.2f}  (T={v['cfg'][3]}, lam={v['cfg'][4]}, val {v['val_agree']:.3f})")
    print("\n diagnostic: corrected arms with predicted z instead of parent z")
    for name in R["arms"]:
        if R["arms"][name]["seeds"][0].get("dev_zpred"):
            reg, agr, _, _ = arm(name, "dev_zpred")
            print(f"  {name:20s} SB regret {reg.mean():.3f} recovery {rec(reg):+.2f} top1 {agr.mean():.3f}")

    print("\n== Screen ==")
    best = min([n for n in rows if n.startswith("G-dyn")], key=lambda n: rows[n].mean())
    loss = best.split("-")[-1]
    ctrl = f"G-copy-{loss}"
    c1 = rec(rows[best]) >= 0.5
    d = rows[ctrl] - rows[best]
    c2 = int((d > 0).sum()) >= 8
    c3 = rows[best].mean() < rows["direct-kl"].mean()
    c4 = R["arms"][best]["head_ms"] <= 2.0
    print(f" 1. {best} recovery {rec(rows[best]):+.2f} -> {c1}")
    print(f" 2. vs {ctrl}: regret diff (copy+G - dyn+G) mean {d.mean():+.4f}, dyn+G better on {int((d > 0).sum())}/10, "
          f"worse {int((d < 0).sum())}; per-instance {np.round(d, 3).tolist()} -> {c2}")
    dd = rows["direct-kl"] - rows[best]
    print(f" 3. vs direct-kl: {rows['direct-kl'].mean():.3f} vs {rows[best].mean():.3f} "
          f"(dyn+G better on {int((dd > 0).sum())}/10) -> {c3}")
    print(f" 4. head {R['arms'][best]['head_ms']:.2f} ms -> {c4}")
    print(f" SCREEN PASSED: {c1 and c2 and c3 and c4}")
    for n in ("G-copy-kl", "G-copy-rec", "direct-kl"):
        print(f"  {n} recovery {rec(rows[n]):+.2f} (≥ 0.5: {rec(rows[n]) >= 0.5})")


if __name__ == "__main__":
    main(sys.argv[1])
