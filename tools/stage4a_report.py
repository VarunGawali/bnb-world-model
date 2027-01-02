"""
Stage 4A report from results/stage4/stage4a_raw.json (gates and definitions in
docs/research/stage4a-plan.md §2-§3, committed before execution).

    PYTHONPATH=. python tools/stage4a_report.py
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tools.stage4a_analyze import DIRS, TRAIN, SELECT, FLOOR, LIFT_ABS, REC_FRAC

GATE_NZ, GATE_DIST, GATE_CORR, GATE_WINS, GATE_BEAT = 0.20, 0.20, 0.10, 4, 0.05


def main():
    R = json.load(open("results/stage4/stage4a_raw.json"))
    import tools.stage3_train as T
    D = T.load()
    seeds = D["seed"]
    m = T.make("Grel"); m.load_state_dict(torch.load(T.MODELS / "Grel_s1.pt")); m.eval()
    rows_sel = np.flatnonzero(np.isin(seeds, SELECT))
    gp = T.predict(m, D, torch.as_tensor(rows_sel))["gain"].numpy().astype(np.float64)
    off = {s: np.flatnonzero(seeds == s)[0] for s in SELECT}
    pos = {int(r): i for i, r in enumerate(rows_sel)}
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("Stage 4A — saved-data analysis of price-ray child dual bounds (exploratory; gates pre-committed)")
    eps = np.array([r["eps"] for r in R]); thr = np.array([r["thr"] for r in R])
    P(f"parents {len(R)} (training sample {sum(r['seed'] in TRAIN for r in R)}, selection {sum(r['seed'] in SELECT for r in R)}); "
      f"reconstruction ε median {np.median(eps):.1e}, max {eps.max():.1e}; nonzero threshold median {np.median(thr):.1e}, "
      f"max {thr.max():.1e}; borderline prices {sum(r['bord_y'] for r in R)}, borderline reduced costs {sum(r['bord_r'] for r in R)}")
    summary = {}
    for grp, gs in (("selection 1640-1644", SELECT), ("training sample", TRAIN)):
        P(f"\n######## {grp} ########")
        recs = [r for r in R if r["seed"] in gs]
        for dname in DIRS:
            cls, ftype, lifts, rec_frac, lift_fb, viol, bord, both = Counter(), Counter(), [], [], [], 0, 0, []
            per_inst = {}
            for r in recs:
                st = per_inst.setdefault(r["seed"], dict(nz=[], dist=[], SL=[], e=[], Lg=[], Lres=[]))
                Ls = []
                for q, cr in enumerate(r["cand"]):
                    if cr is None or dname not in cr:
                        Ls.append(None); continue
                    g = np.array(cr["g"]); L = np.array([cr[dname][0]["lift"], cr[dname][1]["lift"]])
                    for side in (0, 1):
                        e = cr[dname][side]
                        nz = e["lift"] > r["thr"]
                        if e["s0"] <= 0:
                            k = 1
                        elif not nz:
                            k = 2
                        elif e["lift"] / max(g[side], 1e-12) < REC_FRAC:
                            k = 3
                        else:
                            k = 4
                        cls[k] += 1
                        if e["s0"] > 0:
                            ftype[e["ftype"]] += 1
                            lift_fb.append(e["lift_fb"])
                        if nz:
                            lifts.append(e["lift"]); rec_frac.append(e["lift"] / max(g[side], 1e-12))
                        viol += int(e["lift"] > g[side] + 1e-4)
                        bord += int(LIFT_ABS < e["lift"] <= r["thr"])
                        st["nz"].append(nz)
                    both.append(bool((L > r["thr"]).all()))
                    Ls.append(np.where(L > r["thr"], L, 0.0))
                valid = [x for x in Ls if x is not None]
                if len(valid) >= 2:
                    V = np.array(valid)
                    st["dist"].append(bool((V.max(0) - V.min(0) > r["thr"]).any()))
                # residual correlation on full parents (selection only)
                if r["seed"] in SELECT and all(x is not None for x in Ls):
                    i = pos[off[r["seed"]] + r["t"]]
                    gt = np.array([cr["g"] for cr in r["cand"]])
                    S = np.log(np.maximum(np.clip(gt, 0, None), FLOOR)).sum(1)
                    Sh = np.log(np.maximum(gp[i], FLOOR)).sum(1)
                    e_ = (S - S.mean()) - (Sh - Sh.mean())
                    V = np.array(Ls)
                    SL = np.log(np.maximum(V, FLOOR)).sum(1)
                    st["SL"].append(SL - SL.mean()); st["e"].append(e_)
                    st["Lg"].append((V.ravel(), gt.ravel()))
                    st["Lres"].append((V.ravel(), (np.clip(gt, 0, None) - gp[i]).ravel()))
            n = sum(cls.values())
            corr = {}
            for s, st in per_inst.items():
                if st["SL"]:
                    x = np.concatenate(st["SL"]); y = np.concatenate(st["e"])
                    corr[s] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else np.nan
            nz_rate = np.mean([np.mean(st["nz"]) for st in per_inst.values() if st["nz"]])
            dist_rate = np.mean([np.mean(st["dist"]) for st in per_inst.values() if st["dist"]])
            P(f"\n-- direction: {dname} --")
            P(f"  candidate-sides {n}: class 1 no slope {cls[1] / n:.3f} | 2 immediate block {cls[2] / n:.3f} | "
              f"3 saturation {cls[3] / n:.3f} | 4 substantial (L/g >= {REC_FRAC}) {cls[4] / n:.4f}")
            nf = sum(ftype.values())
            if nf:
                P(f"  first blocking event (positive-slope cases, {nf}): " +
                  ", ".join(f"{k} {v / nf:.3f}" for k, v in ftype.most_common()) +
                  f"; lift at first block median {np.median(lift_fb):.2e}")
            P(f"  nonzero-lift rate {nz_rate:.4f}; both siblings positive {np.mean(both) if both else 0:.4f}; distinguishing nodes {dist_rate:.4f}; "
              f"validity violations {viol}; borderline lifts {bord}")
            if lifts:
                P(f"  nonzero lifts: median {np.median(lifts):.4f}, max {np.max(lifts):.4f}; recovered L/g median {np.median(rec_frac):.3f}")
            if gs == SELECT:
                P("  centred log-product residual correlation per instance: " + " ".join(f"{s}:{corr.get(s, np.nan):+.3f}" for s in SELECT))
                dc = []
                for s in SELECT:
                    st = per_inst[s]
                    if st["Lg"]:
                        Lv = np.concatenate([a for a, _ in st["Lg"]]); gv = np.concatenate([b for _, b in st["Lg"]])
                        rv = np.concatenate([b for _, b in st["Lres"]])
                        dc.append((np.corrcoef(Lv, gv)[0, 1] if Lv.std() > 0 else np.nan, np.corrcoef(Lv, rv)[0, 1] if Lv.std() > 0 else np.nan))
                dc = np.array(dc, float)
                P(f"  raw directional corr (mean over instances): L vs g {np.nanmean(dc[:, 0]) if np.isfinite(dc[:, 0]).any() else np.nan:+.3f}, "
                  f"L vs (g − ĝ_G-rel) {np.nanmean(dc[:, 1]) if np.isfinite(dc[:, 1]).any() else np.nan:+.3f}")
                summary[dname] = dict(nz=float(nz_rate), dist=float(dist_rate), corr=corr, cls={k: cls[k] / n for k in (1, 2, 3, 4)},
                                      ftype={k: v / max(nf, 1) for k, v in ftype.items()}, viol=viol)
    # cosines
    ce = [cr["cos_exact_cg2"] for r in R for cr in r["cand"] if cr and "cos_exact_cg2" in cr]
    cl = [cr["cos_exact_local"] for r in R for cr in r["cand"] if cr and "cos_exact_local" in cr]
    P(f"\ndirection similarity: cos(exact, CG-2) median {np.median(ce):.3f}; cos(exact, local) median {np.median(cl):.3f}")
    P("\n== Gates (selection 1640-1644): nonzero >= 20%, distinguishing >= 20%, residual corr >= 0.10 on >= 4/5, beats local by >= 0.05 ==")
    loc = np.nanmean([summary["local"]["corr"].get(s, np.nan) for s in SELECT]) if np.isfinite([summary["local"]["corr"].get(s, np.nan) for s in SELECT]).any() else np.nan
    res = {}
    for dname in DIRS:
        S = summary[dname]
        cs = [S["corr"].get(s, np.nan) for s in SELECT]
        g1, g2 = S["nz"] >= GATE_NZ, S["dist"] >= GATE_DIST
        g3 = sum(np.isfinite(c) and c >= GATE_CORR for c in cs) >= GATE_WINS
        mc = np.nanmean(cs) if np.isfinite(cs).any() else np.nan
        # an undefined correlation is insufficient evidence (§3.3): with the local one undefined,
        # "beats local" is UNESTABLISHED, not passed (corrected after user review, 2026-12-31)
        if dname == "local":
            g4, g4s = True, "—"
        elif not (np.isfinite(mc) and np.isfinite(loc)):
            g4, g4s = False, "unestablished"
        else:
            g4 = mc - loc >= GATE_BEAT; g4s = "ok" if g4 else "fail"
        ok = bool(g1 and g2 and g3 and g4)
        res[dname] = ok
        P(f"  {dname:6s}: nonzero {S['nz']:.4f} [{'ok' if g1 else 'fail'}]  distinguishing {S['dist']:.4f} [{'ok' if g2 else 'fail'}]  "
          f"corr mean {mc:+.3f} wins {sum(np.isfinite(c) and c >= GATE_CORR for c in cs)}/5 [{'ok' if g3 else 'fail'}]  "
          f"vs local {g4s}  -> {'PASS' if ok else 'FAIL'}")
    table = {(True, True): "informative and potentially affordable", (True, False): "mechanism promising; approximation insufficient",
             (False, False): "insufficient evidence for this direction generator", (False, True): "approximation effect requires explanation"}
    P(f"\nexact / CG-2: {'pass' if res['exact'] else 'fail'} / {'pass' if res['cg2'] else 'fail'} -> {table[(res['exact'], res['cg2'])]}")
    Path("results/stage4/stage4a_report.txt").write_text("\n".join(lines) + "\n")
    json.dump(dict(summary=summary, gates=res), open("results/stage4/stage4a_summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
