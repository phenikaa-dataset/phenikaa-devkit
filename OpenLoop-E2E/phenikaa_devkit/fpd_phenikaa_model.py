"""Trainable FPD-Drive student for Phenikaa FT (ADE/FDE/collision focus)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from phenikaa_devkit.fpd_phenikaa_data import EGO_W


FPD_ROOT = Path(__file__).resolve().parents[1] / "methods" / "FPD-Drive"


def _ensure_fpd_path() -> None:
    import sys

    root = str(FPD_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def build_phenikaa_cfg(
    *,
    checkpoint: str | Path,
    backbone_weights: str | Path,
    fut_ts: int = 10,
    denoise_steps: int = 4,
    num_cams: int = 6,
) -> DictConfig:
    """pro_v1 preset adapted for Phenikaa (fut_ts=10 @ 2Hz, 6 cams like DiffusionDrive)."""
    _ensure_fpd_path()
    base = OmegaConf.load(FPD_ROOT / "configs/inference/pro_v1.yaml")
    base.model.config.num_poses = int(fut_ts)
    base.model.config.image_backbone.model_weights = str(backbone_weights)
    base.model.config.image_backbone.finetune = False
    base.joint.refiner.num_inference_steps = int(denoise_steps)
    base.evaluation.checkpoint_path = str(checkpoint)
    # Enable 6 camera slots (pro_v1 default is 4: f0/l0/r0/b0).
    # Empty → non-empty so FPDplanner.num_cams == 6.
    if int(num_cams) >= 6:
        base.model.config.cam_l1 = [3]
        base.model.config.cam_r1 = [3]
    base.evaluation.source = "phenikaa"
    return base


@torch.no_grad()
def load_fpd_checkpoint(
    model: nn.Module, ckpt_path: str | Path, *, src_poses: int = 8, dst_poses: int = 10
) -> None:
    """Load pro/base student weights; adapt pose-dependent tensors for fut_ts≠8."""
    _ensure_fpd_path()
    from fpd_drive.navsim import _load_checkpoint_state_dict

    state, container = _load_checkpoint_state_dict(str(ckpt_path))
    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    model_sd = model.state_dict()
    adapted: dict[str, torch.Tensor] = {}
    skipped = []
    for k, v in state.items():
        if k not in model_sd:
            skipped.append(k)
            continue
        tgt = model_sd[k]
        if tuple(v.shape) == tuple(tgt.shape):
            adapted[k] = v
            continue
        # traj MLP last layer: [poses*3, ffn] or bias [poses*3]
        if v.ndim == 2 and v.shape[1] == tgt.shape[1] and v.shape[0] == src_poses * 3 and tgt.shape[0] == dst_poses * 3:
            w = tgt.clone()
            w[: v.shape[0]].copy_(v)
            adapted[k] = w
            continue
        if v.ndim == 1 and v.shape[0] == src_poses * 3 and tgt.shape[0] == dst_poses * 3:
            w = tgt.clone()
            w[: v.shape[0]].copy_(v)
            adapted[k] = w
            continue
        # pos_embed first linear: [ffn, poses*3]
        if v.ndim == 2 and v.shape[0] == tgt.shape[0] and v.shape[1] == src_poses * 3 and tgt.shape[1] == dst_poses * 3:
            w = tgt.clone()
            w[:, : v.shape[1]].copy_(v)
            adapted[k] = w
            continue
        # embedding / rotary tables along pose axis 0
        if v.ndim >= 1 and v.shape[0] == src_poses and tgt.shape[0] == dst_poses and v.shape[1:] == tgt.shape[1:]:
            w = tgt.clone()
            w[:src_poses].copy_(v)
            adapted[k] = w
            continue
        # scene_embeds: (1, n_cam_src, T, C) → (1, n_cam_dst, T, C) for 4→6 cams
        if (
            "scene_embeds" in k
            and v.ndim == 4
            and tgt.ndim == 4
            and v.shape[0] == tgt.shape[0]
            and v.shape[2:] == tgt.shape[2:]
            and v.shape[1] < tgt.shape[1]
        ):
            w = tgt.clone()
            w[:, : v.shape[1]].copy_(v)
            adapted[k] = w
            continue
        skipped.append(f"{k}:{tuple(v.shape)}->{tuple(tgt.shape)}")

    missing, unexpected = model.load_state_dict(adapted, strict=False)
    print(
        f"[FPD] load {ckpt_path} container={container} "
        f"adapted={len(adapted)} skipped={len(skipped)} "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )


class PhenikaaFPD(nn.Module):
    """FPDplanner + DDIM Refiner with Phenikaa planning losses."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        _ensure_fpd_path()
        from diffsynth.planning.fpd_planner.model import FPDplanner
        from diffsynth.planning.fpd_planner.refiner import Refiner

        self.cfg = cfg
        self.fut_ts = int(cfg.model.config.num_poses)
        self.fpd_planner = FPDplanner(cfg.model.config)
        ref = cfg.joint.refiner
        self.refiner = Refiner(
            dim=int(cfg.model.config.tf_d_model),
            num_poses=int(cfg.model.config.num_poses),
            state_size=3,
            num_layers=int(ref.num_layers),
            num_heads=int(ref.num_heads),
            hidden_dim=int(ref.hidden_dim),
            dropout=float(ref.dropout),
            diffusion_type="ddim",
            num_inference_steps=int(ref.num_inference_steps),
            ddim_num_train_timesteps=int(ref.ddim_num_train_timesteps),
            ddim_beta_schedule=str(ref.ddim_beta_schedule),
            ddim_beta_start=float(ref.ddim_beta_start),
            ddim_beta_end=float(ref.ddim_beta_end),
            ego_status_dim=int(ref.ego_status_dim),
        )
        self.denoise_steps = int(ref.num_inference_steps)
        # Past 2s @ 2Hz (4×2) → add to ego token (zero-init = pretrained behavior at start)
        d_model = int(cfg.model.config.tf_d_model)
        self.his_proj = nn.Linear(8, d_model)
        nn.init.zeros_(self.his_proj.weight)
        nn.init.zeros_(self.his_proj.bias)

    def _ego_token(self, status: torch.Tensor, ego_his: torch.Tensor | None) -> torch.Tensor:
        if status.ndim == 3:
            status = status[:, -1]
        ego = self.fpd_planner.hist_encoding(status)  # (B, D)
        if ego_his is not None:
            ego = ego + self.his_proj(ego_his.reshape(ego_his.shape[0], -1))
        return ego

    def freeze_backbone(self) -> None:
        n_train = n_fr = 0
        for name, p in self.named_parameters():
            if "image_backbone" in name or "scene_embeds" in name:
                p.requires_grad = False
                n_fr += p.numel()
            else:
                p.requires_grad = True
                n_train += p.numel()
        print(
            f"[freeze] trainable={n_train/1e6:.2f}M frozen_backbone={n_fr/1e6:.2f}M "
            f"(planner+refiner+scorer)"
        )

    def _score_logits(self, features, scene_features, proposals):
        ego = self._ego_token(features["ego_status"], features.get("ego_his"))[:, None]
        b, c = proposals.shape[:2]
        embedded = self.fpd_planner.pos_embed(proposals.reshape(b, c, -1))
        tokens = self.fpd_planner.scorer_attention(embedded, scene_features) + ego
        logits, *_ = self.fpd_planner.scorer(proposals, tokens)
        # Weighted sum of PDMS-like heads → selection score (same spirit as ranking_weights)
        w = {
            "no_at_fault_collisions": 0.9,
            "drivable_area_compliance": 0.9,
            "ego_progress": 8.0,
            "time_to_collision_within_bound": 4.0,
            "comfort": 2.0,
            "driving_direction_compliance": 0.0,
        }
        score = None
        for k, logit in logits.items():
            s = torch.sigmoid(logit.float())
            term = float(w.get(k, 1.0)) * s
            score = term if score is None else score + term
        return score  # (B, N)

    def forward_train(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        image = batch["image"]
        ego = batch["ego_status"]
        if ego.ndim == 2:
            ego_feat = ego.unsqueeze(1)  # (B,1,11) — last used
        else:
            ego_feat = ego
        features = {
            "image": image,
            "ego_status": ego_feat,
            "ego_his": batch.get("ego_his"),
        }

        scene = self.fpd_planner.encode_scene_features(features)
        if batch.get("ego_his") is not None and scene.ndim == 3:
            scene = scene + self.his_proj(batch["ego_his"].reshape(batch["ego_his"].shape[0], -1))[
                :, None, :
            ]
        pred = self.fpd_planner(features, scene_features=scene)
        proposals = pred["proposals"]  # (B,N,T,3)

        ego_ref = ego_feat[:, -1, 3:].to(device=proposals.device, dtype=proposals.dtype)
        # Train-time DDIM (refiner.sample is @torch.no_grad — call _sample_ddim).
        residual = torch.randn_like(proposals)
        refined = self.refiner._sample_ddim(
            residual,
            proposals,
            scene.to(dtype=proposals.dtype),
            ego_ref,
            self.denoise_steps,
        )

        gt = batch["gt_traj"].to(device=proposals.device, dtype=proposals.dtype)
        mask = batch["gt_mask"].to(device=proposals.device, dtype=proposals.dtype)
        # Best-of-N by masked L1 on xy
        with torch.no_grad():
            # refined (B,N,T,2), gt (B,T,2)
            err = (refined[..., :2] - gt[:, None, :, :2]).abs()
            m = mask[:, None, :, None]
            dist = (err * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1.0)
            best = dist.argmin(dim=1)  # (B,)

        b_idx = torch.arange(refined.shape[0], device=refined.device)
        selected = refined[b_idx, best]  # (B,T,3)

        # L1 traj (xy + light yaw)
        l1_xy = ((selected[..., :2] - gt[..., :2]).abs() * mask[..., None]).sum() / mask.sum().clamp_min(1.0) / 2.0
        l1_yaw = ((selected[..., 2] - gt[..., 2]).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        loss_reg = l1_xy + 0.1 * l1_yaw

        # Scorer: push best proposal score up (CE)
        scores = self._score_logits(features, scene, refined.detach())
        loss_cls = F.cross_entropy(scores, best)

        # Soft collision: ego path vs agent centers (BEV)
        loss_col = self._collision_loss(selected[..., :2], batch, mask)

        loss = loss_reg + 0.2 * loss_cls + 0.5 * loss_col
        return {
            "loss": loss,
            "loss_reg": loss_reg.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_col": loss_col.detach(),
            "traj": selected.detach(),
        }

    @torch.no_grad()
    def forward_infer(self, batch: dict[str, Any]) -> torch.Tensor:
        self.eval()
        image = batch["image"]
        ego = batch["ego_status"]
        ego_feat = ego.unsqueeze(1) if ego.ndim == 2 else ego
        features = {
            "image": image,
            "ego_status": ego_feat,
            "ego_his": batch.get("ego_his"),
        }
        scene = self.fpd_planner.encode_scene_features(features)
        if batch.get("ego_his") is not None and scene.ndim == 3:
            scene = scene + self.his_proj(batch["ego_his"].reshape(batch["ego_his"].shape[0], -1))[
                :, None, :
            ]
        pred = self.fpd_planner(features, scene_features=scene)
        proposals = pred["proposals"]
        ego_ref = ego_feat[:, -1, 3:].to(device=proposals.device, dtype=proposals.dtype)
        refined = self.refiner.sample(
            proposals,
            scene.to(dtype=proposals.dtype),
            ego_ref,
            num_inference_steps=max(self.denoise_steps, 8),
        )
        scores = self._score_logits(features, scene, refined)
        best = scores.argmax(dim=1)
        b_idx = torch.arange(refined.shape[0], device=refined.device)
        return refined[b_idx, best]  # (B,T,3)

    def _collision_loss(
        self, traj_xy: torch.Tensor, batch: dict[str, Any], mask: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable proximity penalty to nearby agents (xy only)."""
        boxes = batch["agent_boxes"].to(device=traj_xy.device, dtype=traj_xy.dtype)  # B,N,7
        am = batch["agent_mask"].to(device=traj_xy.device, dtype=traj_xy.dtype)  # B,N
        if am.sum() < 1:
            return traj_xy.new_zeros(())
        # agent centers
        centers = boxes[..., :2]  # B,N,2
        # dist[b,t,n]
        d = torch.cdist(traj_xy, centers)  # B,T,N
        # clearance ≈ half ego width + half agent width
        half_w = 0.5 * boxes[..., 4].clamp_min(0.5) + 0.5 * EGO_W + 0.3
        # soft hinge
        pen = F.relu(half_w[:, None, :] - d)  # B,T,N
        pen = pen * am[:, None, :] * mask[:, :, None]
        denom = (am.sum() * mask.sum().clamp_min(1.0)).clamp_min(1.0)
        return pen.sum() / denom
