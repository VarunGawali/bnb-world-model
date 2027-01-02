"""
Stage 3B offline report (pre-registered in docs/research/stage3a-plan.md §10.5, §11).

    PYTHONPATH=. python tools/stage3_offline_analyze.py > results/stage3/offline_analysis.txt

Per arm: F/G hyper-parameter chosen by mean selection regret over seeds
(1640-1644). Every metric is averaged over the 3 training seeds per reporting
instance (1645-1649), then over instances; "wins" count instances.
"""
import json
from pathlib import Path

import numpy as np

D = Path("results/stage3/train")
REPORT = [str(s) for s in range(1645, 1650)]
GRID = (0.1, 0.3, 1.0)


def runs(arm, hp=None):
    pat = f"{arm}_s*" + (f"_hp{hp}" if hp is not None else "") + ".json"
    return [json.load(open(p)) for p in sorted(D.glob(pat)) if (hp is not None) or "_hp" not in p.name]


def pick(arm):
    if arm not in "FG":
        return runs(arm), None
    sel = {hp: np.mean([r["select_regret"] for r in runs(arm, hp)]) for hp in GRID}
    hp = min(sel, key=sel.get)
    return runs(arm, hp), (hp, sel)


def per_inst(rs, key):
    return np.array([np.mean([r["report"][s][key] for r in rs]) for s in REPORT])


def turn(rs):
    return np.array([np.mean([r["turnover_mae"][s] for r in rs]) for s in REPORT])


def main():
    A = {}
    print("Stage 3B offline report — reporting instances 1645-1649, mean of 3 training seeds\n")
    for arm in "BCDEFG":
        rs, hp = pick(arm)
        A[arm] = rs
        if hp:
            print(f"{arm}: selected hp {hp[0]} (selection regret by hp: " +
                  ", ".join(f"{k}: {v:.4f}" for k, v in hp[1].items()) + ")")
    a3 = per_inst(A["B"], "regret_a3")
    print("\nProduct regret over A-3's top-3 (exact SB3 rule; log units; SB3 = 0)")
    print(f"{'arm':4s} {'params':>7s} {'regret':>7s} {'vs A-3':>8s} {'recovered':>9s} {'agree SB3':>9s}  per-instance regret")
    print(f"{'A-3':4s} {'':>7s} {a3.mean():7.4f} {'':>8s} {'':>9s} {np.mean(per_inst(A['B'], 'agree') * 0 + 0.455):>9s}" if False else
          f"{'A-3':4s} {'':>7s} {a3.mean():7.4f} {'':>8s} {'':>9s} {'':>9s}  " + " ".join(f"{x:.3f}" for x in a3))
    for arm in "BCDEFG":
        r = per_inst(A[arm], "regret")
        ag = per_inst(A[arm], "agree")
        print(f"{arm:4s} {A[arm][0]['n_params']:7d} {r.mean():7.4f} {r.mean() - a3.mean():+8.4f} {100 * (1 - r.mean() / a3.mean()):8.1f}% "
              f"{ag.mean():9.3f}  " + " ".join(f"{x:.3f}" for x in r) + f"   better than A-3 on {(r < a3).sum()}/5")

    print("\nDirectional prediction (log(g + 1e-3) units)")
    print(f"{'arm':4s} {'dir MAE':>8s} {'swap MAE':>9s} {'m MAE':>7s} {'a MAE':>7s} {'dir acc':>8s} {'always-up':>9s}")
    for arm in "CDEFG":
        f = lambda k: per_inst(A[arm], k).mean()
        print(f"{arm:4s} {f('dir_mae'):8.3f} {f('swap_mae'):9.3f} {f('m_mae'):7.3f} {f('a_mae'):7.3f} {f('dir_acc'):8.3f} {f('always_up_acc'):9.3f}")
    g = np.mean([np.mean([r["report"][s]["comp_mae_scaled"] for r in A["G"]], 0) for s in REPORT], 0)
    print(f"G component MAE (training-s.d. units): own rows {g[0]:.3f}, other rows {g[1]:.3f}, R+ + R- {g[2]:.3f}")

    print("\nPre-registered comparisons (product regret; lower is better; wins = instances)")
    for x, y, q in [("C", "B", "directional outcomes"), ("D", "C", "explicit transition"), ("D", "E", "direction understanding"),
                    ("F", "D", "successor supervision"), ("G", "D", "decomposition (theory)"), ("G", "C", "structured vs direct")]:
        rx, ry = per_inst(A[x], "regret"), per_inst(A[y], "regret")
        print(f"  {x} vs {y} ({q}): {rx.mean():.4f} vs {ry.mean():.4f}, Δ {rx.mean() - ry.mean():+.4f}, {x} better on {(rx < ry).sum()}/5")
    dx, ex = per_inst(A["D"], "dir_mae"), per_inst(A["E"], "dir_mae")
    sd, se = per_inst(A["D"], "swap_mae") - dx, per_inst(A["E"], "swap_mae") - ex
    print(f"  D vs E directional error: {dx.mean():.3f} vs {ex.mean():.3f} (D lower on {(dx < ex).sum()}/5); "
          f"swapped − correct child error: D {sd.mean():+.3f}, E {se.mean():+.3f}")

    print("\nSuccessor criterion: fractional-set turnover probe MAE (held-out query; |F_c \\ F_p| + |F_p \\ F_c|)")
    inp = json.load(open(D / "inputs_probe.json"))["turnover_mae"]
    ti = np.array([inp[s] for s in REPORT])
    T = {arm: turn(A[arm]) for arm in "BCDEFG"}
    print(f"  inputs-only reference {ti.mean():.3f}   " + "  ".join(f"{a} {T[a].mean():.3f}" for a in "BCDEFG"))
    best_direct = "B" if T["B"].mean() <= T["C"].mean() else "C"
    for L in "DFG":
        red = 100 * (1 - T[L].mean() / T[best_direct].mean())
        wins = int((T[L] < T[best_direct]).sum())
        ok = red >= 5 and wins >= 4
        print(f"  {L} vs {best_direct}: {red:+.1f}% MAE reduction, lower on {wins}/5 -> {'PASS' if ok else 'FAIL'} (needs >= 5% and >= 4/5)")


if __name__ == "__main__":
    main()
