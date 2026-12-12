"""
trainer.py — Training and validation loops for all five phases.

Phase 1 : Policy head     — imitation learning from strong branching.
Phase 2 : Value head      — dual bound regression (encoder + policy frozen).
Phase 3 : Dynamics        — latent transition prediction (encoder frozen).
Phase 4 : Joint           — end-to-end fine-tuning of all components.
Phase 5 : Cut selection   — cut imitation from SCIP (encoder frozen).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from collections import defaultdict
from scipy.stats import spearmanr
from tqdm.auto import tqdm

from .losses import (
    policy_loss_masked,
    policy_loss_soft,
    value_loss as _value_loss,
    integrality_loss,
    dynamics_loss as _dynamics_loss,
    var_reconstruction_loss as _var_recon_loss,
    subtree_size_loss as _subtree_size_loss,
    cost_to_go_loss as _cost_to_go_loss,
    cutting_plane_loss,
)
import json
from .checkpoint import save_checkpoint, load_weights_only
from bnb_wm.data.datasets import raw_paths_to_transitions


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_oom(exc: Exception) -> bool:
    """True if an exception is a CUDA out-of-memory error.

    Graph sizes vary a lot across instances (SC-hard nodes have far more edges),
    so an unlucky batch can transiently exceed GPU memory. Rather than let one
    such batch kill a multi-hour run, the training loops skip it (freeing its
    memory) and continue — a handful of skipped batches per epoch is harmless.
    """
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _recover_oom(optimizer=None):
    """Free the failed batch's memory so the loop can continue."""
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _var_mask_and_batch(pyg_batch):
    """Return (var_mask, batch_vec_for_vars) from a PyG batch."""
    var_mask  = pyg_batch.node_type == 0
    batch_vec = pyg_batch.batch[var_mask]
    return var_mask, batch_vec


def _frac_mask_from_features(x_var: torch.Tensor) -> torch.Tensor | None:
    """
    Fractional variable mask from Ecole NodeBipartite variable features.

    Ecole feature layout (19-dim):
        index 13 = sol_val   (LP solution value)
        index 14 = sol_frac  (|sol_val - round(sol_val)|, pre-computed by Ecole)

    Using sol_frac directly (index 14) is preferred; fall back to computing
    from sol_val (index 13) if the tensor is narrower than 15 columns.
    """
    if x_var.size(1) > 14:
        return x_var[:, 14] > 0.05          # sol_frac pre-computed by Ecole
    if x_var.size(1) > 13:
        lp_vals = x_var[:, 13]              # sol_val
        return (lp_vals - lp_vals.round()).abs() > 0.05
    return None


def _run_policy_batch(model, batch, device, soft_alpha=0.5, soft_temp=1.0):
    """Forward pass + policy loss for one transition batch.

    Uses soft/ranking imitation (KL to the full SB score distribution, blended
    with hard CE) when the batch carries `sb_scores`; otherwise falls back to
    plain masked cross-entropy. `soft_alpha`/`soft_temp` tune the blend/target.
    """
    pyg_batch, metas = batch
    pyg_batch = pyg_batch.to(device)

    scores, z = model(pyg_batch)

    losses, top1 = [], 0
    offset = 0
    for meta in metas:
        n_v    = meta["n_vars"]
        logits = scores[offset : offset + n_v]
        aset   = meta["action_set"].to(device)
        lbl    = meta["local_label"]
        if "sb_scores" in meta:
            loss, acc, _ = policy_loss_soft(
                logits, aset, meta["sb_scores"].to(device), lbl,
                alpha=soft_alpha, temp=soft_temp)
        else:
            loss, acc, _ = policy_loss_masked(logits, aset, lbl)
        losses.append(loss)
        top1  += acc
        offset += n_v

    return torch.stack(losses).mean(), top1 / len(metas)


def _run_value_batch(model, batch, device):
    """Forward pass + value loss for one transition batch."""
    pyg_batch, metas = batch
    pyg_batch = pyg_batch.to(device)

    h_vars, z      = model.encode(pyg_batch)
    var_mask, bvec = _var_mask_and_batch(pyg_batch)
    frac_mask      = _frac_mask_from_features(pyg_batch.x[var_mask])

    targets = torch.tensor(
        [m["norm_db"] for m in metas], dtype=torch.float32, device=device
    )
    preds = model.value_pred(z, h_vars, bvec, frac_mask)

    return _value_loss(preds, targets), preds.detach().cpu(), targets.cpu()


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Unified trainer for all five training phases.

    Args:
        model    : BnBWorldModel
        device   : torch.device
        ckpt_dir : Path — where to save checkpoints
        amp      : bool — enable AMP (recommended on GPU)
    """

    def __init__(self, model, device, ckpt_dir, amp=True):
        self.model    = model
        self.device   = device
        self.ckpt_dir = ckpt_dir
        self.amp      = amp and (device.type == "cuda")
        self.scaler   = GradScaler("cuda", enabled=self.amp)
        self.history  = defaultdict(list)
        # Latent-overshooting horizon for Phase 3 (0 = one-step teacher forcing
        # only). Set by train_dynamics from config.
        self.overshoot_depth = 0

    # ------------------------------------------------------------------
    # Phase 1 — Policy
    # ------------------------------------------------------------------
    def train_policy(self, train_loader, val_loader, epochs, lr=1e-3,
                     patience=None):
        """Imitation learning: all params trainable."""
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        best_val_acc = 0.0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self._epoch_policy(
                train_loader, optimizer, training=True
            )
            val_loss, val_acc = self._epoch_policy(
                val_loader, None, training=False
            )
            scheduler.step()

            self.history["p1_train_loss"].append(train_loss)
            self.history["p1_train_acc"].append(train_acc)
            self.history["p1_val_acc"].append(val_acc)

            print(
                f"[Phase1] Epoch {epoch:02d} | "
                f"TrainAcc={train_acc:.3f} | ValAcc={val_acc:.3f} | "
                f"ValLoss={val_loss:.3f} | LR={optimizer.param_groups[0]['lr']:.1e}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve = 0
                save_checkpoint(
                    self.model, optimizer, epoch,
                    {"val_acc": val_acc},
                    self.ckpt_dir / "phase1_best.pt",
                )
                print("  Saved best Phase 1 model")
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"  Early stop at epoch {epoch} "
                          f"(no val improvement for {patience} epochs)")
                    break

        save_checkpoint(
            self.model, optimizer, epochs, {}, self.ckpt_dir / "phase1_final.pt"
        )
        print(f"\nBest Val Acc (Phase 1): {best_val_acc:.4f}")

    def _epoch_policy(self, loader, optimizer, training):
        self.model.train() if training else self.model.eval()
        total_loss = total_acc = n = 0

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for batch in tqdm(loader, desc="Train" if training else "Val", leave=False):
                if training:
                    optimizer.zero_grad(set_to_none=True)
                try:
                    with autocast("cuda", enabled=self.amp):
                        loss, acc = _run_policy_batch(self.model, batch, self.device)

                    if training:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.scaler.step(optimizer)
                        self.scaler.update()

                    total_loss += loss.item()
                    total_acc  += acc
                    n += 1
                except RuntimeError as e:
                    if _is_oom(e):
                        _recover_oom(optimizer if training else None)
                        continue
                    raise

        # Guard empty loaders (e.g. a tiny stratified val split) — inf so an
        # empty val never masquerades as the best checkpoint.
        if n == 0:
            return float("inf"), 0.0
        return total_loss / n, total_acc / n

    # ------------------------------------------------------------------
    # Phase 2 — Value
    # ------------------------------------------------------------------
    def train_value(self, train_loader, val_loader, epochs, lr=5e-4,
                    patience=None):
        """Train value head with encoder + policy frozen."""
        for name, p in self.model.named_parameters():
            p.requires_grad = "value" in name

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        print(f"Trainable params (Phase 2): {sum(p.numel() for p in trainable):,}")

        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        best_spearman = -1.0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            train_loss = self._epoch_value_train(train_loader, optimizer)
            spearman_r = self._epoch_value_val(val_loader)
            scheduler.step()

            self.history["p2_train_loss"].append(train_loss)
            self.history["p2_val_spearman"].append(spearman_r)

            print(
                f"[Phase2] Epoch {epoch:02d} | "
                f"TrainLoss={train_loss:.4f} | ValSpearman={spearman_r:.3f} | "
                f"LR={optimizer.param_groups[0]['lr']:.1e}"
            )

            if spearman_r > best_spearman:
                best_spearman = spearman_r
                no_improve = 0
                save_checkpoint(
                    self.model, optimizer, epoch,
                    {"val_spearman": spearman_r},
                    self.ckpt_dir / "phase2_best.pt",
                )
                print("  Saved best Phase 2 model")
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"  Early stop at epoch {epoch} "
                          f"(no val improvement for {patience} epochs)")
                    break

        save_checkpoint(
            self.model, optimizer, epochs, {}, self.ckpt_dir / "phase2_final.pt"
        )
        print(f"\nBest Spearman (Phase 2): {best_spearman:.4f}")
        for p in self.model.parameters():
            p.requires_grad = True

    def _epoch_value_train(self, loader, optimizer):
        self.model.train()
        total_loss = n = 0
        for batch in tqdm(loader, desc="Value Train", leave=False):
            optimizer.zero_grad(set_to_none=True)
            try:
                with autocast("cuda", enabled=self.amp):
                    loss, _, _ = _run_value_batch(self.model, batch, self.device)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], 1.0
                )
                self.scaler.step(optimizer)
                self.scaler.update()
                total_loss += loss.item()
                n += 1
            except RuntimeError as e:
                if _is_oom(e):
                    _recover_oom(optimizer)
                    continue
                raise
        return total_loss / n if n else float("inf")

    def _epoch_value_val(self, loader):
        self.model.eval()
        preds_all, tgts_all = [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Value Val", leave=False):
                try:
                    _, preds, tgts = _run_value_batch(self.model, batch, self.device)
                except RuntimeError as e:
                    if _is_oom(e):
                        _recover_oom()
                        continue
                    raise
                preds_all.extend(preds.numpy().tolist())
                tgts_all.extend(tgts.numpy().tolist())
        r, _ = spearmanr(preds_all, tgts_all)
        return float(r)

    # ------------------------------------------------------------------
    # Phase 3 — Dynamics
    # ------------------------------------------------------------------
    def _transition_loss(self, z_pred, z_next, logvar, tmask):
        """Base one-step transition loss: masked MSE, or Gaussian NLL when the
        model is heteroscedastic (logvar given)."""
        if logvar is not None:
            logvar = logvar.clamp(-8.0, 8.0)     # numerical stability
            per = 0.5 * (torch.exp(-logvar) * (z_pred - z_next) ** 2 + logvar)
            if tmask is None:
                return per.mean()
            m = tmask.unsqueeze(-1).float()
            return (per * m).sum() / (m.sum().clamp_min(1.0) * z_pred.size(-1))
        if tmask is None:
            return _dynamics_loss(z_pred, z_next)
        m = tmask.unsqueeze(-1).float()
        return ((z_pred - z_next) ** 2 * m).sum() / \
            (m.sum().clamp_min(1.0) * z_pred.size(-1))

    def _overshoot_and_ground(self, z_seq, a_seq, d_seq, z_next_seq, tmask,
                              bound_tgt):
        """Multi-anchor latent overshooting with dual-bound grounding.

        Rolls the dynamics forward `_overshoot_k` steps from several anchor
        positions and supervises the free-running predictions (and their
        predicted bound) against the real future. Returns a scalar loss (0 if
        overshooting is disabled).
        """
        k_max = int(getattr(self, "_overshoot_k", 0) or 0)
        if k_max <= 0:
            return z_seq.new_zeros(())
        T, H = z_seq.size(1), z_seq.size(-1)
        anchors = [a for a in getattr(self, "_overshoot_anchors", None)
                   or sorted({0, T // 3, (2 * T) // 3}) if a < T - 1]
        if not anchors:
            return z_seq.new_zeros(())
        total = z_seq.new_zeros(())
        for a0 in anchors:
            kk = min(k_max, T - a0)
            d_slice = d_seq[:, a0:a0 + kk] if d_seq is not None else None
            preds = self.model.dynamics.rollout(
                z_seq[:, a0], a_seq[:, a0:a0 + kk], d_seq=d_slice)   # [B, kk, H]
            tgt = z_next_seq[:, a0:a0 + kk]
            if tmask is not None:
                om = tmask[:, a0:a0 + kk].unsqueeze(-1).float()
                total = total + ((preds - tgt) ** 2 * om).sum() / \
                    (om.sum().clamp_min(1.0) * H)
            else:
                total = total + F.mse_loss(preds, tgt)
            # Grounding: the rolled-out latents must still decode to the right
            # dual bound (keeps compounding predictions on the manifold).
            if bound_tgt is not None:
                bp = self.model.dynamics_bound_pred(preds)          # [B, kk]
                bt = bound_tgt[:, a0:a0 + kk]
                if tmask is not None:
                    om2 = tmask[:, a0:a0 + kk].float()
                    per = F.huber_loss(bp, bt, delta=1.0, reduction="none")
                    total = total + 0.5 * (per * om2).sum() / \
                        om2.sum().clamp_min(1.0)
                else:
                    total = total + 0.5 * F.huber_loss(bp, bt, delta=1.0)
        return total / len(anchors)

    @torch.no_grad()
    def dynamics_rollout_diagnostic(self, loader, max_depth=8, save_path=None):
        """
        k-step rollout drift diagnostic (multi-step-lookahead health check).

        Free-runs the dynamics from each sequence's start — feeding predictions
        back in — and measures, at every rollout depth k, how far the predicted
        latent has drifted from the real one and how wrong the decoded dual bound
        has become. A model with good multi-step lookahead keeps both roughly
        flat as k grows; a drifting model's curves blow up. This is the single
        number that tells us whether the residual/overshoot/grounding upgrades
        actually flattened the drift — and it doubles as a paper figure.

        Returns (and optionally saves as JSON) a dict:
            depth       : [1..K]
            latent_mse  : mean squared error of z_hat_k vs real z_k, per depth
            bound_mae   : mean |bound_pred(z_hat_k) - real bound|, per depth
            count       : number of (masked) samples contributing at each depth
        """
        self.model.eval()
        K = int(max_depth)
        lat_se = [0.0] * K   # summed latent squared error per depth
        bnd_ae = [0.0] * K   # summed bound absolute error per depth
        cnt    = [0.0] * K   # sample counts per depth

        for batch in loader:
            d = batch if isinstance(batch, dict) else dict(zip(
                ("z_seq", "a_seq", "z_next_seq"), batch))
            if "batch_graphs" in d and "z_seq" not in d:
                d = self._online_encode_raw_batch(d)
                if d is None:
                    continue
            z_seq      = d["z_seq"].to(self.device)
            a_seq      = d["a_seq"].to(self.device)
            z_next_seq = d["z_next_seq"].to(self.device)
            d_seq = d.get("dir_seq")
            d_seq = d_seq.to(self.device) if d_seq is not None else None
            tmask = d.get("time_mask")
            tmask = tmask.to(self.device) if tmask is not None else None
            bnd_t = d.get("bound_next_seq")
            bnd_t = bnd_t.to(self.device) if bnd_t is not None else None

            T = z_seq.size(1)
            k = min(K, T)
            if k <= 0:
                continue
            preds = self.model.dynamics.rollout(
                z_seq[:, 0], a_seq[:, :k],
                d_seq=d_seq[:, :k] if d_seq is not None else None)   # [B, k, H]

            for j in range(k):
                m = (tmask[:, j].float() if tmask is not None
                     else torch.ones(z_seq.size(0), device=self.device))
                lat = ((preds[:, j] - z_next_seq[:, j]) ** 2).mean(-1)   # [B]
                lat_se[j] += float((lat * m).sum().item())
                cnt[j]    += float(m.sum().item())
                if bnd_t is not None:
                    bp = self.model.dynamics_bound_pred(preds[:, j])     # [B]
                    bnd_ae[j] += float(((bp - bnd_t[:, j]).abs() * m).sum().item())

        depth = list(range(1, K + 1))
        latent_mse = [lat_se[j] / cnt[j] if cnt[j] > 0 else float("nan")
                      for j in range(K)]
        bound_mae = [bnd_ae[j] / cnt[j] if cnt[j] > 0 else float("nan")
                     for j in range(K)]
        out = {"depth": depth, "latent_mse": latent_mse,
               "bound_mae": bound_mae, "count": cnt}

        print("\n[Phase3] k-step rollout drift (free-running):")
        print("  depth |  latent_mse |  bound_mae |   n")
        for j in range(K):
            print(f"  {depth[j]:5d} | {latent_mse[j]:11.5f} | "
                  f"{bound_mae[j]:10.5f} | {int(cnt[j])}")
        if save_path is not None:
            with open(save_path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"  saved -> {save_path}")
        return out

    def _online_encode_raw_batch(self, d: dict) -> dict | None:
        """Encode a raw-graph batch from RawSequenceDataset into transitions.

        Called when _dynamics_batch_loss receives batch_graphs instead of z_seq.
        Gradients flow through the encoder, so with --phase3_train_encoder the
        GNN and dynamics train jointly. Produces the same transition-aligned
        targets as SequenceDataset (per-variable recon, reward, shifted
        direction/bound, last path node masked) via raw_paths_to_transitions.
        Returns None on OOM (caller skips the batch).
        """
        try:
            gb = d["batch_graphs"].to(self.device)
            h_vars_all, z_all = self.model.encode(gb)
            var_mask = gb.node_type == 0
            return raw_paths_to_transitions(
                h_vars_all, z_all, gb.batch[var_mask], d["batch_sizes"],
                d["branch_vars"], d["dir_seq"], d["bound_seq"],
                max_vars_recon=64,   # SequenceDataset default
            )
        except Exception as exc:
            if _is_oom(exc):
                _recover_oom()
                return None
            raise

    def _dynamics_batch_loss(self, batch):
        """
        Compute the Phase-3 dynamics loss for one batch.

        Accepts either a tuple (legacy) or a dict (extensible). All terms
        beyond the base latent-transition loss activate only when their inputs
        are present, so the same code path serves whatever the loader supplies.

        Tuple forms (backward compatible):
            (z_seq, a_seq, z_next_seq)
            (z_seq, a_seq, z_next_seq, hv_seq, hv_next_seq, var_mask)

        Dict form (preferred) keys:
            z_seq, a_seq, z_next_seq                 (required)
            hv_seq, hv_next_seq, var_mask            (optional: per-var recon)
            bound_next_seq                           (optional: Gap-2 grounding)

        Loss terms:
            latent transition   (always)
            per-variable recon  (if hv_* present)   — enables the rollout
            grounded dual bound (if bound present)  — Gap 2, anchors the latent
        """
        # Normalise to a dict.
        if isinstance(batch, dict):
            d = batch
        elif len(batch) == 3:
            d = dict(zip(("z_seq", "a_seq", "z_next_seq"), batch))
        else:
            d = dict(zip(
                ("z_seq", "a_seq", "z_next_seq", "hv_seq", "hv_next_seq",
                 "var_mask"),
                batch,
            ))

        # Online encoding path: batch_graphs present means the loader yielded raw
        # PyG graphs (RawSequenceDataset / --phase3_train_encoder). Encode the
        # full path graph with the live encoder (gradients flow through GNN).
        if "batch_graphs" in d and "z_seq" not in d:
            d = self._online_encode_raw_batch(d)
            if d is None:
                return torch.tensor(0.0, device=self.device, requires_grad=True)

        z_seq      = d["z_seq"].to(self.device)
        a_seq      = d["a_seq"].to(self.device)
        z_next_seq = d["z_next_seq"].to(self.device)
        # Branch direction per transition (+1/-1/0). Absent for legacy batches.
        d_seq = d.get("dir_seq")
        if d_seq is not None:
            d_seq = d_seq.to(self.device)

        # Time-padding mask (present when batching variable-length trajectories).
        tmask = d.get("time_mask")
        if tmask is not None:
            tmask = tmask.to(self.device)

        # Base transition prediction. A heteroscedastic model also predicts a
        # per-dim log-variance and is trained with Gaussian NLL, modelling the
        # transition's aleatoric uncertainty instead of forcing a mean fit.
        hetero = getattr(self.model.dynamics, "heteroscedastic", False)
        logvar = None
        if hetero:
            z_pred, logvar = self.model.dynamics.forward(
                z_seq, a_seq, d_seq, return_logvar=True)
        else:
            z_pred = self.model.dynamics_forward(z_seq, a_seq, d_seq)

        has_vars = d.get("hv_seq") is not None
        if has_vars:
            hv_seq = d["hv_seq"].to(self.device)
            # Same as forward_with_vars but reusing the z_pred computed above.
            hv_pred = self.model.dynamics.var_dynamics(hv_seq, z_pred, a_seq)

        loss = self._transition_loss(z_pred, z_next_seq, logvar, tmask)

        if has_vars:
            # var_mask already spans only valid time positions.
            loss = loss + _var_recon_loss(
                hv_pred,
                d["hv_next_seq"].to(self.device),
                d["var_mask"].to(self.device),
            )

        # Multi-anchor latent overshooting (+ rollout grounding). Unroll the
        # dynamics autoregressively — feeding its own predictions back in — from
        # SEVERAL start anchors (not just z_0), and supervise each predicted step
        # against the real future latent. This trains the free-running-from-
        # anywhere regime inference actually uses. The rolled-out latents are
        # also grounded against the real dual bound so compounding predictions
        # stay decodable (anti-drift). The horizon `_overshoot_k` follows an
        # epoch curriculum set in train_dynamics.
        bound_tgt = d.get("bound_next_seq")
        if bound_tgt is not None:
            bound_tgt = bound_tgt.to(self.device)
        loss = loss + self._overshoot_and_ground(
            z_seq, a_seq, d_seq, z_next_seq, tmask, bound_tgt)

        # Gap 2: ground the predicted latent against the next real dual bound.
        if d.get("bound_next_seq") is not None:
            bound_pred = self.model.dynamics_bound_pred(z_pred)   # [B, T]
            bound_tgt  = d["bound_next_seq"].to(self.device)
            if tmask is None:
                loss = loss + 0.5 * F.huber_loss(bound_pred, bound_tgt, delta=1.0)
            else:
                per = F.huber_loss(bound_pred, bound_tgt, delta=1.0,
                                   reduction="none")
                loss = loss + 0.5 * (per * tmask.float()).sum() / \
                    tmask.float().sum().clamp_min(1.0)

        # Fix 3: train the reward head to predict the per-step dual-bound
        # improvement, so the MuZero-style rollout return is grounded.
        if d.get("reward_seq") is not None:
            r_pred = self.model.dynamics_reward_pred(z_pred)      # [B, T]
            r_tgt  = d["reward_seq"].to(self.device)
            if tmask is None:
                loss = loss + 0.5 * F.huber_loss(r_pred, r_tgt, delta=1.0)
            else:
                per = F.huber_loss(r_pred, r_tgt, delta=1.0, reduction="none")
                loss = loss + 0.5 * (per * tmask.float()).sum() / \
                    tmask.float().sum().clamp_min(1.0)

        return loss

    def train_dynamics(self, train_loader, val_loader, epochs, lr=5e-4,
                       overshoot_depth=0, patience=None, train_encoder=False):
        """
        Train DynamicsTransformer on pre-computed trajectory sequences.

        The encoder is frozen. Each batch yields:
            z_seq      : [B, T, H]  encoder outputs along trajectory
            a_seq      : [B, T, H]  action embeddings (branching var h_vars)
            z_next_seq : [B, T, H]  true next encoder outputs (targets)

        The SequenceDataset is responsible for pre-computing z and a
        values using the frozen encoder from Phase 1/2.

        If the loader also yields per-variable embedding sequences, the
        dynamics model's per-variable head is supervised jointly. This is
        what keeps predicted future h_vars on the real-encoder manifold, so
        the policy can be re-run on predicted states during the latent
        rollout without distribution drift. Loader batch forms supported:

            (z_seq, a_seq, z_next_seq)
            (z_seq, a_seq, z_next_seq, hv_seq, hv_next_seq, var_mask)
        """
        self.overshoot_depth = overshoot_depth
        # Train the dynamics transformer AND its two prediction heads. dyn_bound
        # (Gap 2) and dyn_reward (Fix 3) are top-level modules whose parameter
        # names do NOT contain "dynamics", so they must be named explicitly or
        # they would stay frozen and never learn.
        # train_encoder=True (raw path graphs encoded online) also trains the
        # encoder; it used to be re-frozen here, silently ignoring the flag.
        for name, p in self.model.named_parameters():
            p.requires_grad = (
                "dynamics" in name or "dyn_bound" in name or "dyn_reward" in name
                or (train_encoder and name.startswith("encoder"))
            )

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        print(f"Trainable params (Phase 3): {sum(p.numel() for p in trainable):,}"
              f" | overshoot_depth={overshoot_depth}")

        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        best_val_loss = float("inf")
        no_improve = 0

        # Overshoot curriculum: ramp the rollout horizon 1 -> overshoot_depth
        # over the first ~60% of epochs, so long-horizon free-running is trained
        # only once the one-step model is reasonable (stable, standard practice).
        ramp_epochs = max(1, int(0.6 * epochs))

        for epoch in range(1, epochs + 1):
            if self.overshoot_depth and self.overshoot_depth > 0:
                self._overshoot_k = max(1, min(
                    self.overshoot_depth,
                    round(self.overshoot_depth * epoch / ramp_epochs)))
            else:
                self._overshoot_k = 0

            self.model.train()
            total_loss = n = 0

            for batch in tqdm(
                train_loader,
                desc=f"Dyn Train Epoch {epoch} (k={self._overshoot_k})",
                leave=False,
            ):
                optimizer.zero_grad(set_to_none=True)
                try:
                    with autocast("cuda", enabled=self.amp):
                        loss = self._dynamics_batch_loss(batch)

                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()

                    total_loss += loss.item()
                    n += 1
                except Exception as exc:
                    if _is_oom(exc):
                        _recover_oom(optimizer)
                        continue
                    raise

            # Validation
            self.model.eval()
            val_loss_sum = val_n = 0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Dyn Val", leave=False):
                    try:
                        val_loss_sum += self._dynamics_batch_loss(batch).item()
                        val_n += 1
                    except Exception as exc:
                        if _is_oom(exc):
                            _recover_oom()
                            continue
                        raise

            train_loss = total_loss / n if n else float("inf")
            val_loss   = val_loss_sum / val_n if val_n > 0 else float("inf")
            scheduler.step()

            self.history["p3_train_loss"].append(train_loss)
            self.history["p3_val_loss"].append(val_loss)

            print(
                f"[Phase3] Epoch {epoch:02d} | "
                f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                save_checkpoint(
                    self.model, optimizer, epoch,
                    {"val_loss": val_loss},
                    self.ckpt_dir / "phase3_best.pt",
                )
                print("  Saved best Phase 3 model")
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"  Early stop at epoch {epoch} "
                          f"(no val improvement for {patience} epochs)")
                    break

        save_checkpoint(
            self.model, optimizer, epochs, {}, self.ckpt_dir / "phase3_final.pt"
        )

        # k-step rollout drift diagnostic on the BEST weights — tells us whether
        # the residual/overshoot/grounding upgrades flattened the multi-step
        # drift curve, and is saved for the paper figure.
        best = self.ckpt_dir / "phase3_best.pt"
        if best.exists():
            load_weights_only(self.model, best, device=self.device)
        diag_depth = max(8, (self.overshoot_depth or 0) + 2)
        self._overshoot_k = 0     # diagnostic must not affect training state
        self.history["p3_rollout_diag"] = self.dynamics_rollout_diagnostic(
            val_loader, max_depth=diag_depth,
            save_path=self.ckpt_dir / "phase3_rollout_diag.json")

        for p in self.model.parameters():
            p.requires_grad = True

    # ------------------------------------------------------------------
    # Phase 4 — Joint fine-tuning
    # ------------------------------------------------------------------
    def train_joint(self, train_loader, val_loader, epochs, lr=1e-4,
                    pos_weight=None, patience=None, dyn_loader=None,
                    dyn_weight=0.5, train_all=False):
        """End-to-end fine-tuning: policy + value + integrality (+ dynamics).

        With `dyn_loader` (a RawSequenceDataset loader, i.e. raw path graphs
        encoded online) every step also adds `dyn_weight * L_dyn`, so the
        encoder, dynamics and heads move together and the encoder cannot
        drift away from the latents the dynamics model was trained on.
        Without it the encoder and dynamics are frozen and only the heads are
        fine-tuned (same reason).

        The former value-consistency term (V(imagined child) == V(parent))
        is gone: it pulled every imagined child towards its parent's value,
        erasing the differences a rollout needs. Predicted children are
        anchored to their real next dual bound inside L_dyn instead.
        """
        joint_all = dyn_loader is not None
        # train_all without a dyn_loader: the ablation "joint fine-tune without
        # the dynamics loss" (encoder trains, dynamics gets no gradient).
        for name, p in self.model.named_parameters():
            frozen = (not joint_all and not train_all) and (
                name.startswith("encoder") or "dynamics" in name
                or "dyn_bound" in name or "dyn_reward" in name)
            p.requires_grad = not frozen
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        mode = ("joint with dynamics loss" if joint_all else
                "all parameters, NO dynamics loss (ablation)" if train_all else
                "heads only (encoder + dynamics frozen)")
        print(f"[Phase4] {mode}"
              f"; trainable params {n_tr:,}")
        dyn_iter = iter(dyn_loader) if joint_all else None

        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )
        pw = pos_weight.to(self.device) if pos_weight is not None else None
        best_val_acc = 0.0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = total_acc = n = 0
            n_skipped = n_dyn_skipped = 0

            for batch in tqdm(train_loader, desc=f"Joint Epoch {epoch}", leave=False):
                pyg_batch, metas = batch
                pyg_batch = pyg_batch.to(self.device)

                optimizer.zero_grad(set_to_none=True)

                try:
                    with autocast("cuda", enabled=self.amp):
                        h_vars, z      = self.model.encode(pyg_batch)
                        var_mask, bvec = _var_mask_and_batch(pyg_batch)
                        frac_mask      = _frac_mask_from_features(pyg_batch.x[var_mask])

                        # Broadcast z to each variable for Pointer Network
                        z_per_var = z[pyg_batch.batch[var_mask]]
                        scores    = self.model.policy(h_vars, z_per_var)

                        # Policy loss
                        p_losses, top1 = [], 0
                        offset = 0
                        for meta in metas:
                            n_v    = meta["n_vars"]
                            logits = scores[offset : offset + n_v]
                            aset   = meta["action_set"].to(self.device)
                            if "sb_scores" in meta:
                                ploss, acc, _ = policy_loss_soft(
                                    logits, aset,
                                    meta["sb_scores"].to(self.device),
                                    meta["local_label"],
                                )
                            else:
                                ploss, acc, _ = policy_loss_masked(
                                    logits, aset, meta["local_label"]
                                )
                            p_losses.append(ploss)
                            top1  += acc
                            offset += n_v
                        p_loss = torch.stack(p_losses).mean()

                        # Value loss (on real encoder latents)
                        targets_v = torch.tensor(
                            [m["norm_db"] for m in metas],
                            dtype=torch.float32, device=self.device,
                        )
                        v_pred_real = self.model.value_pred(z, h_vars, bvec, frac_mask)
                        v_loss = _value_loss(v_pred_real, targets_v)

                        # Integrality loss
                        targets_i = torch.tensor(
                            [m["is_leaf"] for m in metas],
                            dtype=torch.float32, device=self.device,
                        )
                        depth = torch.tensor(
                            [m.get("depth", 0) for m in metas],
                            dtype=torch.float32, device=self.device,
                        )
                        n_frac = torch.tensor(
                            [m.get("n_frac", 0) for m in metas],
                            dtype=torch.float32, device=self.device,
                        )
                        i_logit = self.model.integrality_logit(z, depth, n_frac)
                        i_loss  = integrality_loss(i_logit, targets_i, pw)

                        # Subtree-size loss (supervised on true node counts from the
                        # collected traces). Trained here so it shares the encoder
                        # with the value head. Skipped if the data lacks the target.
                        if all("subtree_size" in m for m in metas):
                            targets_s = torch.tensor(
                                [m["subtree_size"] for m in metas],
                                dtype=torch.float32, device=self.device,
                            )
                            s_pred = self.model.subtree_size_pred(
                                z, h_vars, bvec, frac_mask
                            )
                            s_loss = _subtree_size_loss(s_pred, targets_s)
                        else:
                            s_loss = torch.zeros((), device=self.device)

                        # Cost-to-go loss (Gap 3): Monte-Carlo return n_steps - t.
                        # Needs no DFS ordering, so it trains on the non-DFS traces.
                        if all("steps_to_go" in m for m in metas):
                            targets_c = torch.tensor(
                                [m["steps_to_go"] for m in metas],
                                dtype=torch.float32, device=self.device,
                            )
                            c_pred = self.model.cost_to_go_pred(
                                z, h_vars, bvec, frac_mask
                            )
                            c_loss = _cost_to_go_loss(c_pred, targets_c)
                        else:
                            c_loss = torch.zeros((), device=self.device)

                        loss = (
                            p_loss + 0.5 * v_loss + 0.1 * i_loss
                            + 0.3 * s_loss + 0.5 * c_loss
                        )

                    self.scaler.scale(loss).backward()
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    loss = None
                    _recover_oom(optimizer)
                    n_skipped += 1
                    continue
                head_loss = float(loss.item())
                del loss

                # Dynamics loss on a raw path batch, back-propagated separately so the
                # transition batch's activations are already freed (memory).
                if joint_all:
                    try:
                        dbatch = next(dyn_iter)
                    except StopIteration:
                        dyn_iter = iter(dyn_loader)
                        dbatch = next(dyn_iter)
                    try:
                        with autocast("cuda", enabled=self.amp):
                            l_dyn = self._dynamics_batch_loss(dbatch)
                        self.scaler.scale(dyn_weight * l_dyn).backward()
                        self.history.setdefault("p4_dyn_loss", []).append(float(l_dyn.item()))
                        head_loss += dyn_weight * float(l_dyn.item())
                        del l_dyn
                    except Exception as exc:
                        if not _is_oom(exc):
                            raise
                        _recover_oom()          # keep the head gradients, drop this path
                        n_dyn_skipped += 1

                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(optimizer)
                self.scaler.update()

                total_loss += head_loss
                total_acc  += top1 / len(metas)
                n += 1

            scheduler.step()
            train_loss = total_loss / n if n else float("inf")
            _, val_acc = self._epoch_policy(val_loader, None, training=False)

            self.history["p4_train_loss"].append(train_loss)
            self.history["p4_val_acc"].append(val_acc)

            print(
                f"[Phase4] Epoch {epoch:02d} | "
                f"TotalLoss={train_loss:.4f} | ValAcc={val_acc:.3f}"
                + (f" | skipped OOM batches {n_skipped} (dyn {n_dyn_skipped})"
                   if n_skipped or n_dyn_skipped else "")
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve = 0
                save_checkpoint(
                    self.model, optimizer, epoch,
                    {"val_acc": val_acc},
                    self.ckpt_dir / "phase4_best.pt",
                )
                print("  Saved best Phase 4 model")
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"  Early stop at epoch {epoch} "
                          f"(no val improvement for {patience} epochs)")
                    break

        save_checkpoint(
            self.model, optimizer, epochs, {}, self.ckpt_dir / "phase4_final.pt"
        )

    # ------------------------------------------------------------------
    # Phase 5 — Cut selection
    # ------------------------------------------------------------------
    def train_cuts(self, train_loader, val_loader, epochs, lr=5e-4,
                   pos_weight=None, patience=None):
        """
        Train CuttingPlaneHead to imitate SCIP's cut selection.

        Encoder is frozen; only CuttingPlaneHead parameters are updated.

        Loader yields (pyg_batch, metas) where each meta contains:
            cut_features : Tensor [n_cuts, 6]   per-cut feature vectors
            cut_labels   : Tensor [n_cuts]       1 = cut selected by SCIP
                                                  and improved LP bound

        After training, all parameters are unfrozen for Phase 4 joint
        fine-tuning if it has not already been run.
        """
        for name, p in self.model.named_parameters():
            p.requires_grad = "cutting_planes" in name

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        print(f"Trainable params (Phase 5): {sum(p.numel() for p in trainable):,}")

        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        pw = pos_weight.to(self.device) if pos_weight is not None else None
        best_val_loss = float("inf")
        no_improve = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = n = 0

            for batch in tqdm(
                train_loader, desc=f"Cuts Train Epoch {epoch}", leave=False
            ):
                pyg_batch, metas = batch
                pyg_batch = pyg_batch.to(self.device)

                optimizer.zero_grad(set_to_none=True)

                try:
                    with autocast("cuda", enabled=self.amp):
                        _, z = self.model.encode(pyg_batch)

                        cut_losses = []
                        for b_idx, meta in enumerate(metas):
                            cut_feats  = meta["cut_features"].to(self.device)   # [n_cuts, 6]
                            cut_labels = meta["cut_labels"].to(self.device)     # [n_cuts]
                            if cut_feats.size(0) == 0:
                                continue
                            scores = self.model.cut_scores(cut_feats, z[b_idx])
                            cut_losses.append(
                                cutting_plane_loss(scores, cut_labels, pw)
                            )

                        if not cut_losses:
                            continue
                        loss = torch.stack(cut_losses).mean()

                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()

                    total_loss += loss.item()
                    n += 1
                except RuntimeError as e:
                    if _is_oom(e):
                        _recover_oom(optimizer)
                        continue
                    raise

            # Validation
            self.model.eval()
            val_loss_sum = val_n = 0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Cuts Val", leave=False):
                    pyg_batch, metas = batch
                    pyg_batch = pyg_batch.to(self.device)
                    _, z = self.model.encode(pyg_batch)
                    for b_idx, meta in enumerate(metas):
                        cut_feats  = meta["cut_features"].to(self.device)
                        cut_labels = meta["cut_labels"].to(self.device)
                        if cut_feats.size(0) == 0:
                            continue
                        scores = self.model.cut_scores(cut_feats, z[b_idx])
                        val_loss_sum += cutting_plane_loss(
                            scores, cut_labels, pw
                        ).item()
                        val_n += 1

            train_loss = total_loss / max(n, 1)
            val_loss   = val_loss_sum / max(val_n, 1)
            scheduler.step()

            self.history["p5_train_loss"].append(train_loss)
            self.history["p5_val_loss"].append(val_loss)

            print(
                f"[Phase5] Epoch {epoch:02d} | "
                f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                # P0.8: mark the cut head as trained so the saved checkpoint (and
                # any solver loading it) knows cut_mode=learned is now valid.
                if hasattr(self.model, "cut_head_trained"):
                    self.model.cut_head_trained.fill_(True)
                save_checkpoint(
                    self.model, optimizer, epoch,
                    {"val_loss": val_loss},
                    self.ckpt_dir / "phase5_best.pt",
                )
                print("  Saved best Phase 5 model")
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"  Early stop at epoch {epoch} "
                          f"(no val improvement for {patience} epochs)")
                    break

        save_checkpoint(
            self.model, optimizer, epochs, {}, self.ckpt_dir / "phase5_final.pt"
        )
        for p in self.model.parameters():
            p.requires_grad = True
