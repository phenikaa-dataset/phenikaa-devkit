"""Build DiffusionDrive (nuScenes 6-cam) inputs from a Phenikaa sequence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset import PhenikaaDataset, PhenikaaSequence, ts_to_us

# Official DiffusionDrive/nuScenes camera order.
NUSC_CAM_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

PHENIKAA_CAM_BY_NUSC = {
    "CAM_FRONT": "CAM_P_F",
    "CAM_FRONT_RIGHT": "CAM_P_FR",
    "CAM_FRONT_LEFT": "CAM_P_FL",
    "CAM_BACK": "CAM_P_B",
    "CAM_BACK_LEFT": "CAM_P_L",
    "CAM_BACK_RIGHT": "CAM_P_R",
}

# Config input_shape = (W, H) = (704, 256)
FINAL_W, FINAL_H = 704, 256
IMG_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMG_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _resize_rgb(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    img = Image.fromarray(rgb)
    img = img.resize((out_w, out_h), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def _normalize(rgb_f32: np.ndarray) -> np.ndarray:
    # HWC float RGB -> CHW normalized (mmcv NormalizeMultiviewImage, to_rgb=True)
    x = (rgb_f32 - IMG_MEAN) / IMG_STD
    return x.transpose(2, 0, 1).astype(np.float32)


def _scaled_K(K: np.ndarray, src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    out = K.astype(np.float64).copy()
    sw, sh = src_wh
    dw, dh = dst_wh
    out[0, :] *= dw / sw
    out[1, :] *= dh / sh
    return out


def _lidar2img(K: np.ndarray, camera_to_ego: np.ndarray) -> np.ndarray:
    """4x4 projection: ego/lidar points -> image (homogeneous)."""
    ego_to_cam = np.linalg.inv(camera_to_ego)
    viewpad = np.eye(4, dtype=np.float64)
    viewpad[:3, :3] = K
    return (viewpad @ ego_to_cam).astype(np.float32)


def _cmd_from_future(
    poses: list[np.ndarray],
    timestamps_us: list[int],
    t0_us: int,
    horizon_s: float = 3.0,
) -> np.ndarray:
    """One-hot [right, left, straight] from future ego displacement (nuScenes style)."""
    ts = np.asarray(timestamps_us, dtype=np.int64)
    target = t0_us + int(horizon_s * 1e6)
    i0 = int(np.argmin(np.abs(ts - t0_us)))
    i1 = int(np.argmin(np.abs(ts - target)))
    p0 = poses[i0]
    p1 = poses[i1]
    # displacement in current ego frame
    T_cur_inv = np.linalg.inv(p0)
    d = (T_cur_inv @ p1)[:2, 3]
    # yaw change
    yaw0 = float(np.arctan2(p0[1, 0], p0[0, 0]))
    yaw1 = float(np.arctan2(p1[1, 0], p1[0, 0]))
    dyaw = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
    cmd = np.zeros(3, dtype=np.float32)
    if dyaw > 0.2 or d[0] > 2.0:
        cmd[1] = 1.0  # left
    elif dyaw < -0.2 or d[0] < -2.0:
        cmd[0] = 1.0  # right
    else:
        cmd[2] = 1.0  # straight
    return cmd


def _ego_status_from_poses(
    poses: list[np.ndarray],
    timestamps_us: list[int],
    t0_us: int,
) -> np.ndarray:
    """Approx 10-dim ego_status: accel(3)+gyro(3)+vel(3)+steer(1)."""
    ts = np.asarray(timestamps_us, dtype=np.int64)
    i = int(np.argmin(np.abs(ts - t0_us)))
    i0 = max(0, i - 1)
    i1 = min(len(poses) - 1, i + 1)
    dt = max(1e-3, (ts[i1] - ts[i0]) * 1e-6)
    p0, p1 = poses[i0], poses[i1]
    # velocity in ego frame at t0
    T_inv = np.linalg.inv(poses[i])
    d_world = p1[:3, 3] - p0[:3, 3]
    v_ego = (T_inv[:3, :3] @ d_world) / dt
    yaw0 = float(np.arctan2(p0[1, 0], p0[0, 0]))
    yaw1 = float(np.arctan2(p1[1, 0], p1[0, 0]))
    dyaw = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
    yaw_rate = dyaw / dt
    status = np.zeros(10, dtype=np.float32)
    status[0:3] = 0.0  # accel unknown
    status[3:6] = [0.0, 0.0, yaw_rate]
    status[6:9] = v_ego
    status[9] = 0.0  # steer unknown
    return status


def build_sample(
    ds: PhenikaaDataset,
    seq: PhenikaaSequence,
    frame_id: str,
) -> dict:
    """Return tensors ready for DiffusionDrive simple_test (batch dim included)."""
    frames = seq.frame_ids("lidar")
    timestamps_us = [ts_to_us(f) for f in frames]
    poses = [seq.ego_pose(f) for f in frames]
    t0_us = ts_to_us(frame_id)
    ego_t0 = seq.ego_pose(frame_id)

    extr = ds.load_camera_to_ego()
    imgs = []
    lidar2imgs = []
    focals = []
    for nusc_cam in NUSC_CAM_ORDER:
        cam = PHENIKAA_CAM_BY_NUSC[nusc_cam]
        rgb = _load_rgb(seq.camera_path(cam, frame_id))
        K, (sw, sh) = ds.camera_K(cam)
        rgb_r = _resize_rgb(rgb, FINAL_W, FINAL_H)
        imgs.append(_normalize(rgb_r))
        Ks = _scaled_K(K, (sw, sh), (FINAL_W, FINAL_H))
        l2i = _lidar2img(Ks, extr[cam])
        lidar2imgs.append(l2i)
        focals.append(float(Ks[0, 0]))

    img = torch.from_numpy(np.stack(imgs, axis=0)).unsqueeze(0)  # 1,6,3,H,W
    projection_mat = torch.from_numpy(np.stack(lidar2imgs, axis=0)).unsqueeze(0)
    image_wh = torch.tensor(
        [[[FINAL_W, FINAL_H]] * 6], dtype=torch.float32
    )
    focal = torch.tensor([focals], dtype=torch.float32)
    timestamp = torch.tensor([t0_us * 1e-6], dtype=torch.float64)
    cmd = _cmd_from_future(poses, timestamps_us, t0_us)
    ego_status = _ego_status_from_poses(poses, timestamps_us, t0_us)

    T = ego_t0.astype(np.float32)
    T_inv = np.linalg.inv(ego_t0).astype(np.float32)
    img_metas = [{"T_global": T, "T_global_inv": T_inv}]

    return {
        "img": img,
        "projection_mat": projection_mat,
        "image_wh": image_wh,
        "focal": focal,
        "timestamp": timestamp,
        "gt_ego_fut_cmd": torch.from_numpy(cmd).unsqueeze(0),
        "ego_status": torch.from_numpy(ego_status).unsqueeze(0),
        "img_metas": img_metas,
        "frame_id": frame_id,
        "command": int(cmd.argmax()),
    }
