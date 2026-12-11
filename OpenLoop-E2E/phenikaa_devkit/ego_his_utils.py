"""Helpers for past ego history (2s @ 2Hz → 4 waypoints by default)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def load_ego_his(
    info: dict[str, Any],
    *,
    his_ts: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (his_ts, 2) XY + (his_ts,) mask from info; zero-pad if missing."""
    his = np.asarray(info.get("ego_his_trajs", np.zeros((0, 2))), dtype=np.float32)
    if his.ndim != 2 or his.shape[-1] < 2:
        his = np.zeros((0, 2), dtype=np.float32)
    else:
        his = his[:, :2]
    mask = np.asarray(info.get("ego_his_masks", np.ones((his.shape[0],), np.float32)), dtype=np.float32)
    mask = mask.reshape(-1)
    if his.shape[0] < his_ts:
        pad = his_ts - his.shape[0]
        his = np.concatenate([np.zeros((pad, 2), np.float32), his], axis=0)
        mask = np.concatenate([np.zeros((pad,), np.float32), mask], axis=0)
    else:
        # keep the most recent his_ts points (end of array = closest to t0)
        his = his[-his_ts:]
        mask = mask[-his_ts:]
    return his.astype(np.float32), mask.astype(np.float32)


def past_xy_from_poses(
    poses: list,
    ts_us: list | np.ndarray,
    t0_us: int,
    *,
    his_ts: int = 4,
    dt_s: float = 0.5,
) -> np.ndarray:
    """Past ego XY in the t0 frame, oldest → newest. Same layout as ego_his_trajs."""
    ts = np.asarray(ts_us, dtype=np.int64)
    xy = np.zeros((his_ts, 2), dtype=np.float32)
    if len(poses) == 0:
        return xy
    i0 = int(np.argmin(np.abs(ts - int(t0_us))))
    T0 = np.asarray(poses[i0], dtype=np.float64)
    T0_inv = np.linalg.inv(T0)
    t_min = int(ts[0])
    for k in range(his_ts):
        lag = his_ts - k
        target = int(t0_us) - int(round(lag * dt_s * 1e6))
        if target < t_min:
            continue
        j = int(np.argmin(np.abs(ts - target)))
        rel = T0_inv @ np.asarray(poses[j], dtype=np.float64)
        xy[k] = rel[:2, 3].astype(np.float32)
    return xy


def his_to_tensor(info: dict[str, Any], *, his_ts: int = 4) -> torch.Tensor:
    his, _ = load_ego_his(info, his_ts=his_ts)
    return torch.from_numpy(his).float()
