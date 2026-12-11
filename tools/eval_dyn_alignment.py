"""
eval_dyn_alignment.py — did joint training really train the encoder with the
dynamics model, and do they still agree?

For each checkpoint: relative parameter change of encoder / dynamics / heads
against a reference checkpoint, and the mean Phase-3 dynamics loss (L_dyn,
raw paths encoded by that checkpoint's own encoder) on held-out paths.
Lower L_dyn = encoder latents and dynamics predictions agree.

    PYTHONPATH=. python tools/eval_dyn_alignment.py --data_dir D1 D2 \
        --ref checkpoints/highs_retrain/phase3_best.pt \
        --ckpts checkpoints/retrain_v2/joint/phase4_best.pt ... --batches 200
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def load(path, device):
    from bnb_wm.model.world_model import BnBWorldModel
    from bnb_wm.training.checkpoint import load_weights_only
    m = BnBWorldModel().to(device)
    load_weights_only(m, path, device=device)
    return m.eval()


def rel_change(a, b, prefix):
    num = den = 0.0
    sa, sb = a.state_dict(), b.state_dict()
    for k, v in sa.items():
        if (k.startswith(prefix) and v.dtype.is_floating_point and k in sb
                and torch.isfinite(v).all() and torch.isfinite(sb[k]).all()):
            num += float((v - sb[k]).float().pow(2).sum())
            den += float(sb[k].float().pow(2).sum())
    return (num / max(den, 1e-12)) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--path_len", type=int, default=8)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out")
    a = ap.parse_args()
    from bnb_wm.data.datasets import RawSequenceDataset, make_raw_collate
    from bnb_wm.training.trainer import Trainer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # same file split as scripts/train_highs.py (_split_files, seed 42): use
    # the files after the train portion, i.e. never seen in training
    files = sorted(f for d in a.data_dir for f in Path(d).glob("**/*.npz")
                   if not f.name.endswith("_cut.npz"))
    rng = random.Random(a.seed)
    rng.shuffle(files)
    held = files[int(0.8 * len(files)):]
    ds = RawSequenceDataset(held, max_path_len=a.path_len)
    idx = list(range(len(ds)))
    random.Random(0).shuffle(idx)
    idx = idx[:a.batches]

    ref = load(a.ref, dev)
    out = {"held_out_files": len(held), "paths": len(idx), "results": {}}
    for ck in [a.ref] + a.ckpts:
        m = load(ck, dev)
        tr = Trainer(m, dev, Path("/tmp"), amp=False)
        tr._overshoot_k = 0
        losses = []
        with torch.no_grad():
            for i in idx:
                b = make_raw_collate()([ds[i]])
                try:
                    losses.append(float(tr._dynamics_batch_loss(b)))
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    torch.cuda.empty_cache()
        r = {"L_dyn_mean": float(np.mean(losses)) if losses else None,
             "L_dyn_median": float(np.median(losses)) if losses else None,
             "n": len(losses),
             "rel_change_encoder": rel_change(m, ref, "encoder."),
             "rel_change_dynamics": rel_change(m, ref, "dynamics."),
             "rel_change_policy": rel_change(m, ref, "policy.")}
        out["results"][ck] = r
        print(f"{ck}: L_dyn mean {r['L_dyn_mean']:.4f} median {r['L_dyn_median']:.4f} "
              f"(n={r['n']}) | rel change enc {r['rel_change_encoder']:.4f} "
              f"dyn {r['rel_change_dynamics']:.4f} policy {r['rel_change_policy']:.4f}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
