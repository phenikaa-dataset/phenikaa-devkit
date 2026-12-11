"""DrivoR wrapper for Phenikaa FT — Nav1 ckpt, fut_ts=10 @ 2Hz, freeze DINOv2.

Loss (same spirit as FPD / DiffusionDrive Phenikaa FT):
  L1 traj (ADE/FDE-oriented) + mode CE + soft collision.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from phenikaa_devkit.drivor_phenikaa_data import EGO_W

ROOT = Path(__file__).resolve().parents[1]
DRIVOR_ROOT = ROOT / "methods" / "DrivoR"
DEFAULT_CKPT = DRIVOR_ROOT / "checkpoints" / "drivor_Nav1_25epochs.pth"
DEFAULT_BACKBONE = (
    DRIVOR_ROOT / "weights" / "vit_small_patch14_reg4_dinov2.lvd142m" / "model.safetensors"
)


def _ensure_drivor_path() -> None:
    root = str(DRIVOR_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    # Avoid pytorch_lightning (broken / heavy in OPC) — only used for rank_zero_only logs.
    if "navsim.agents.drivoR.utils.pylogger" not in sys.modules:
        import types
        import logging

        mod = types.ModuleType("navsim.agents.drivoR.utils.pylogger")

        def get_pylogger(name: str = __name__):
            return logging.getLogger(name)

        mod.get_pylogger = get_pylogger  # type: ignore[attr-defined]
        sys.modules["navsim.agents.drivoR.utils.pylogger"] = mod
        # also ensure parent packages exist without importing lightning side-effects
        for pkg in (
            "navsim.agents.drivoR.utils",
        ):
            if pkg not in sys.modules:
                sys.modules[pkg] = types.ModuleType(pkg)


def build_phenikaa_cfg(
    *,
    backbone_weights: str | Path,
    fut_ts: int = 10,
    num_cams: int = 6,
) -> DictConfig:
    """Nav1 DrivoR preset adapted for Phenikaa (fut_ts=10, 6 cams)."""
    _ensure_drivor_path()
    yaml_path = DRIVOR_ROOT / "navsim/planning/script/config/common/agent/drivoR.yaml"
    base = OmegaConf.load(yaml_path)
    cfg = base.config
    cfg.num_poses = int(fut_ts)
    cfg.trajectory_sampling.time_horizon = float(fut_ts) * 0.5
    cfg.trajectory_sampling.interval_length = 0.5
    cfg.image_backbone.model_weights = str(backbone_weights)
    cfg.image_backbone.finetune = False
    cfg.image_backbone.use_lora = True
    # Native Nav1 = 4 cams (f0/l0/r0/b0). Enable l1/r1 for 6-cam Phenikaa.
    if int(num_cams) >= 6:
        cfg.cam_l1 = [3]
        cfg.cam_r1 = [3]
    return cfg


@torch.no_grad()
def load_drivor_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    src_poses: int = 8,
    dst_poses: int = 10,
) -> None:
    """Load Lightning Nav1 weights into PhenikaaDrivoR; adapt poses / cam embeds."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        nk = str(k)
        for pref in ("agent._drivor_model.", "_drivor_model.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
                break
        state[nk] = v

    model_sd = model.state_dict()
    adapted: dict[str, torch.Tensor] = {}
    skipped = []
    for k, v in state.items():
        # strip optional outer wrapper when loading into PhenikaaDrivoR.model
        key = k
        if key.startswith("model."):
            key = key[len("model.") :]
        # also accept keys already relative to DrivoRModel
        tgt_key = None
        for cand in (f"model.{key}", key, f"model.{k}", k):
            if cand in model_sd:
                tgt_key = cand
                break
        if tgt_key is None:
            skipped.append(k)
            continue
        tgt = model_sd[tgt_key]
        if tuple(v.shape) == tuple(tgt.shape):
            adapted[tgt_key] = v
            continue
        # traj MLP last layer: [poses*3, ffn] or bias [poses*3]
        if (
            v.ndim == 2
            and v.shape[1] == tgt.shape[1]
            and v.shape[0] == src_poses * 3
            and tgt.shape[0] == dst_poses * 3
        ):
            w = tgt.clone()
            w[: v.shape[0]].copy_(v)
            adapted[tgt_key] = w
            continue
        if v.ndim == 1 and v.shape[0] == src_poses * 3 and tgt.shape[0] == dst_poses * 3:
            w = tgt.clone()
            w[: v.shape[0]].copy_(v)
            adapted[tgt_key] = w
            continue
        # scene_embeds: (1, C_src, T, D) → (1, C_dst, T, D)
        if (
            "scene_embeds" in tgt_key
            and v.ndim == 4
            and tgt.ndim == 4
            and v.shape[0] == tgt.shape[0]
            and v.shape[2:] == tgt.shape[2:]
            and v.shape[1] < tgt.shape[1]
        ):
            w = tgt.clone()
            w[:, : v.shape[1]].copy_(v)
            adapted[tgt_key] = w
            continue
        # pos_embed first Linear: in_features poses*3
        if (
            v.ndim == 2
            and tgt.ndim == 2
            and v.shape[0] == tgt.shape[0]
            and v.shape[1] == src_poses * 3
            and tgt.shape[1] == dst_poses * 3
        ):
            w = tgt.clone()
            w[:, : v.shape[1]].copy_(v)
            adapted[tgt_key] = w
            continue
        skipped.append(f"{k}:{tuple(v.shape)}!={tuple(tgt.shape)}")

    missing, unexpected = model.load_state_dict(adapted, strict=False)
    print(
        f"[DrivoR] load {ckpt_path} adapted={len(adapted)} "
        f"skipped={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}"
    )


class PhenikaaDrivoR(nn.Module):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        _ensure_drivor_path()
        from navsim.agents.drivoR.drivor_model import DrivoRModel

        self.cfg = cfg
        self.model = DrivoRModel(cfg)
        d_model = int(getattr(cfg, "tf_d_model", None) or getattr(cfg, "hidden_dim", 256) or 256)
        # try common DrivoR config keys
        for key in ("tf_d_model", "d_model", "hidden_size"):
            if hasattr(cfg, key):
                d_model = int(getattr(cfg, key))
                break
        if hasattr(cfg, "trajectory_sampling"):
            pass
        # fallback: match hist_encoding out features if available after build
        self.his_proj = nn.Linear(8, d_model)
        nn.init.zeros_(self.his_proj.weight)
        nn.init.zeros_(self.his_proj.bias)
        # resize to actual hist_encoding output after first forward if needed
        self._his_dim_ready = False

    def _ensure_his_dim(self, ego_tok: torch.Tensor) -> None:
        if self._his_dim_ready:
            return
        d = int(ego_tok.shape[-1])
        if self.his_proj.out_features != d:
            device = ego_tok.device
            dtype = self.his_proj.weight.dtype
            self.his_proj = nn.Linear(8, d).to(device=device, dtype=dtype)
            nn.init.zeros_(self.his_proj.weight)
            nn.init.zeros_(self.his_proj.bias)
        self._his_dim_ready = True

    def freeze_backbone(self) -> None:
        n_train = n_fr = 0
        for name, p in self.named_parameters():
            if "image_backbone" in name or "scene_embeds" in name:
                # keep LoRA trainable inside backbone
                if ".q_a." in name or ".q_b." in name or ".v_a." in name or ".v_b." in name:
                    p.requires_grad = True
                    n_train += p.numel()
                else:
                    p.requires_grad = False
                    n_fr += p.numel()
            else:
                p.requires_grad = True
                n_train += p.numel()
        print(
            f"[freeze] trainable={n_train/1e6:.2f}M frozen_backbone={n_fr/1e6:.2f}M "
            f"(planner+scorer+LoRA)"
        )

    def _score_logits(self, features, proposals):
        status = features["ego_status"]
        if status.ndim == 3:
            status = status[:, -1]
        ego = self.model.hist_encoding(status)
        self._ensure_his_dim(ego)
        if features.get("ego_his") is not None:
            ego = ego + self.his_proj(features["ego_his"].reshape(features["ego_his"].shape[0], -1))
        ego = ego[:, None]
        b, c = proposals.shape[:2]
        # recompute scene for scorer path via forward is heavy; use model internals
        # Encode scene once outside — caller passes proposals only; re-encode here.
        scene = self._encode_scene(features)
        embedded = self.model.pos_embed(proposals.reshape(b, c, -1))
        tokens = self.model.scorer_attention(embedded, scene) + ego
        pred_logit, *_ = self.model.scorer(proposals, tokens)
        w = {
            "no_at_fault_collisions": 0.9,
            "drivable_area_compliance": 0.9,
            "ego_progress": 8.0,
            "time_to_collision_within_bound": 4.0,
            "comfort": 2.0,
            "driving_direction_compliance": 0.0,
        }
        score = None
        for k, logit in pred_logit.items():
            s = torch.sigmoid(logit.float())
            term = float(w.get(k, 1.0)) * s
            score = term if score is None else score + term
        return score

    def _encode_scene(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        ego_status = features["ego_status"]
        if ego_status.ndim == 3:
            batch_size = ego_status.shape[0]
        else:
            batch_size = ego_status.shape[0]
        img = features["image"]
        scene_tokens = self.model.scene_embeds.repeat(batch_size, 1, 1, 1)
        return self.model.image_backbone(img, scene_tokens)

    def forward_train(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        image = batch["image"]
        ego = batch["ego_status"]
        ego_feat = ego.unsqueeze(1) if ego.ndim == 2 else ego
        features = {
            "image": image,
            "ego_status": ego_feat,
            "ego_his": batch.get("ego_his"),
        }

        pred = self.model(features)
        proposals = pred["proposals"]  # (B,N,T,3)

        gt = batch["gt_traj"].to(device=proposals.device, dtype=proposals.dtype)
        mask = batch["gt_mask"].to(device=proposals.device, dtype=proposals.dtype)

        with torch.no_grad():
            err = (proposals[..., :2] - gt[:, None, :, :2]).abs()
            m = mask[:, None, :, None]
            dist = (err * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1.0)
            best = dist.argmin(dim=1)

        b_idx = torch.arange(proposals.shape[0], device=proposals.device)
        selected = proposals[b_idx, best]

        l1_xy = ((selected[..., :2] - gt[..., :2]).abs() * mask[..., None]).sum() / mask.sum().clamp_min(1.0) / 2.0
        l1_yaw = ((selected[..., 2] - gt[..., 2]).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        loss_reg = l1_xy + 0.1 * l1_yaw

        scores = self._score_logits(features, proposals.detach())
        loss_cls = F.cross_entropy(scores, best)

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
        ego = batch["ego_status"]
        ego_feat = ego.unsqueeze(1) if ego.ndim == 2 else ego
        features = {
            "image": batch["image"],
            "ego_status": ego_feat,
            "ego_his": batch.get("ego_his"),
        }
        pred = self.model(features)
        return pred["trajectory"]

    def _collision_loss(
        self, traj_xy: torch.Tensor, batch: dict[str, Any], mask: torch.Tensor
    ) -> torch.Tensor:
        boxes = batch["agent_boxes"].to(device=traj_xy.device, dtype=traj_xy.dtype)
        am = batch["agent_mask"].to(device=traj_xy.device, dtype=traj_xy.dtype)
        if am.sum() < 1:
            return traj_xy.new_zeros(())
        centers = boxes[..., :2]
        d = torch.cdist(traj_xy, centers)
        half_w = 0.5 * boxes[..., 4].clamp_min(0.5) + 0.5 * EGO_W + 0.3
        pen = F.relu(half_w[:, None, :] - d)
        pen = pen * am[:, None, :] * mask[:, :, None]
        denom = (am.sum() * mask.sum().clamp_min(1.0)).clamp_min(1.0)
        return pen.sum() / denom
