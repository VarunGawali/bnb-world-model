"""
label_audit.py — do the stored strong-branching labels prefer near-integral
variables? For sampled training nodes: fractionality (var feature 14) of the
labelled variable (argmax sb_scores over action_set) vs the action set, and
the within-node Spearman between sb_scores and fractionality.
A product-of-gains SB rarely picks a variable with fractionality < 0.1;
a sum / max-of-gains score often does.

    PYTHONPATH=. python tools/label_audit.py --data_dir D1 D2 ... --max_files 150
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", nargs="+", required=True)
    ap.add_argument("--max_files", type=int, default=150)
    ap.add_argument("--per_file", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = {}
    for d in a.data_dir:
        files = sorted(Path(d).glob("traj_*.npz"))
        files = [f for f in files if not f.name.endswith("_cut.npz")]
        random.Random(0).shuffle(files)
        lab_frac, set_frac, rho, low, lab_is_max_frac, label_is_argmax = [], [], [], [], [], []
        for f in files[:a.max_files]:
            try:
                z = np.load(f, allow_pickle=True)
                if "sb_scores" not in z.files:
                    continue
                T = int(z["n_steps"])
                for t in np.random.default_rng(0).permutation(T)[:a.per_file]:
                    aset = np.asarray(z["action_sets"][t], np.int64)
                    sb = np.asarray(z["sb_scores"][t], np.float64)
                    if aset.size < 2 or sb.size != aset.size or not np.isfinite(sb).all():
                        continue
                    vf = np.asarray(z["var_features"][t], np.float64)
                    fr = vf[aset, 14]
                    j = int(sb.argmax())
                    lab_frac.append(fr[j]); set_frac.append(fr.mean())
                    low.append(fr[j] < 0.1)
                    lab_is_max_frac.append(fr[j] >= fr.max() - 1e-9)
                    label_is_argmax.append(int(z["local_branching_label"][t]) == j)
                    if np.ptp(sb) > 0 and np.ptp(fr) > 0:
                        rho.append(spearmanr(sb, fr)[0])
            except Exception as e:
                print("skip", f.name, e)
        r = {"nodes": len(lab_frac), "label_frac_mean": float(np.mean(lab_frac)),
             "label_frac_median": float(np.median(lab_frac)),
             "action_set_frac_mean": float(np.mean(set_frac)),
             "share_label_frac_lt_0.1": float(np.mean(low)),
             "share_label_is_most_fractional": float(np.mean(lab_is_max_frac)),
             "share_stored_label_eq_sb_argmax": float(np.mean(label_is_argmax)),
             "spearman_sb_vs_frac_mean": float(np.mean(rho)) if rho else None}
        out[d] = r
        print(d, json.dumps(r, indent=1), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
