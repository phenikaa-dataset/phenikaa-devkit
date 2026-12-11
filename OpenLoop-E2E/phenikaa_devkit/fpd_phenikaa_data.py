"""Phenikaa → FPD-Drive feature adapter (same infos as DiffusionDrive FT).

Protocol: past 2s ego_his (4 wp @ 2Hz) + future 5s (10 wp @ 2Hz).
Cameras: **6 views** — same order as SparseDrive / DiffusionDrive Phenikaa infos.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from phenikaa_devkit.ego_his_utils import his_to_tensor

# Same 6-cam order as SparseDrive / DiffusionDrive Phenikaa infos
FPD_CAM_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

IMG_W, IMG_H = 1148, 672
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EGO_W = 2.22  # Phenikaa vehicle width (m)


def deltas_to_poses(deltas: np.ndarray, masks: np.ndarray | None = None) -> np.ndarray:
    """(T,2) step deltas → (T,3) cumulative ego poses (x,y,yaw)."""
    d = np.asarray(deltas, dtype=np.float32)
    t = d.shape[0]
    xy = np.cumsum(d, axis=0)
    if masks is not None:
        m = np.asarray(masks, dtype=np.float32).reshape(-1)[:t]
        # zero invalid steps in cumsum sense: keep last valid
        for i in range(t):
            if m[i] < 0.5:
                xy[i] = xy[i - 1] if i else 0.0
    yaw = np.zeros((t,), dtype=np.float32)
    for i in range(t):
        if i == 0:
            yaw[i] = float(math.atan2(float(d[0, 1]), float(d[0, 0]) + 1e-6))
        else:
            step = xy[i] - xy[i - 1]
            if float(np.linalg.norm(step)) < 1e-3:
                yaw[i] = yaw[i - 1]
            else:
                yaw[i] = float(math.atan2(float(step[1]), float(step[0])))
    return np.concatenate([xy, yaw[:, None]], axis=-1)


def build_ego_status11(info: dict) -> np.ndarray:
    """NAVSIM/FPD expects 11-D: pose(3)+vel(2)+accel(2)+command(4)."""
    out = np.zeros(11, dtype=np.float32)
    st = np.asarray(info.get("ego_status", np.zeros(10)), dtype=np.float32).reshape(-1)
    # Phenikaa SparseDrive-style status stores ego-frame velocity around [6:9]
    if st.size >= 9:
        out[3] = float(st[6])
        out[4] = float(st[7])
    cmd = np.asarray(info.get("gt_ego_fut_cmd", [0, 0, 1]), dtype=np.float32).reshape(-1)
    out[7:7 + min(4, cmd.size)] = cmd[:4]
    if cmd.size == 3:
        out[10] = 0.0
    return out


def load_fpd_image(path: str | Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class PhenikaaFPDDataset(Dataset):
    """Fine-tune dataset from phenikaa_infos_{train,val,test}.pkl."""

    def __init__(
        self,
        info_pkl: str | Path,
        *,
        fut_ts: int = 10,
        his_ts: int = 4,
        max_agents: int = 64,
    ) -> None:
        path = Path(info_pkl)
        with path.open("rb") as f:
            payload = pickle.load(f)
        self.infos: list[dict[str, Any]] = (
            payload["infos"] if isinstance(payload, dict) and "infos" in payload else payload
        )
        self.fut_ts = int(fut_ts)
        self.his_ts = int(his_ts)
        self.max_agents = int(max_agents)

    def __len__(self) -> int:
        return len(self.infos)

    def __getitem__(self, index: int) -> dict[str, Any]:
        info = self.infos[index]
        cams = info["cams"]
        images = []
        for name in FPD_CAM_ORDER:
            p = cams[name]["data_path"]
            images.append(load_fpd_image(p))
        image = torch.stack(images, dim=0)  # (4,3,H,W) — f0,l0,r0,b0

        ego_status = torch.from_numpy(build_ego_status11(info)).float()  # (11,)
        ego_his = his_to_tensor(info, his_ts=self.his_ts)  # (4, 2)

        deltas = np.asarray(info["gt_ego_fut_trajs"], dtype=np.float32)
        masks = np.asarray(info["gt_ego_fut_masks"], dtype=np.float32)
        if deltas.shape[0] < self.fut_ts:
            pad = self.fut_ts - deltas.shape[0]
            deltas = np.concatenate([deltas, np.zeros((pad, 2), np.float32)], axis=0)
            masks = np.concatenate([masks, np.zeros((pad,), np.float32)], axis=0)
        else:
            deltas = deltas[: self.fut_ts]
            masks = masks[: self.fut_ts]
        gt_poses = deltas_to_poses(deltas, masks)  # (T,3)

        boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
        if boxes.ndim != 2 or boxes.shape[-1] < 7:
            boxes = np.zeros((0, 7), dtype=np.float32)
        n = boxes.shape[0]
        agent = np.zeros((self.max_agents, 7), dtype=np.float32)
        agent_mask = np.zeros((self.max_agents,), dtype=np.float32)
        n_keep = min(n, self.max_agents)
        if n_keep > 0:
            agent[:n_keep] = boxes[:n_keep, :7]
            agent_mask[:n_keep] = 1.0

        token = str(info.get("token", f"{info.get('sequence_id')}_{info.get('frame_id')}"))
        return {
            "image": image,
            "ego_status": ego_status,
            "ego_his": ego_his,
            "gt_traj": torch.from_numpy(gt_poses).float(),
            "gt_mask": torch.from_numpy(masks).float(),
            "gt_deltas": torch.from_numpy(deltas).float(),
            "agent_boxes": torch.from_numpy(agent).float(),
            "agent_mask": torch.from_numpy(agent_mask).float(),
            "token": token,
            "frame_id": str(info.get("frame_id", "")),
            "sequence_id": str(info.get("sequence_id", "")),
            "dataset": str(info.get("dataset", "")),
        }


def collate_fpd(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (
        "image",
        "ego_status",
        "ego_his",
        "gt_traj",
        "gt_mask",
        "gt_deltas",
        "agent_boxes",
        "agent_mask",
    ):
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    for k in ("token", "frame_id", "sequence_id", "dataset"):
        out[k] = [b[k] for b in batch]
    return out
