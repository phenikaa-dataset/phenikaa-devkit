#!/usr/bin/env python3
"""Convert SparseDrive Phenikaa infos → VAD temporal infos.

Adds VAD-required fields: can_bus, gt_ego_his_trajs (past 2s), gt_ego_lcf_feat,
prev/next/frame_idx/fut_valid_flag, sensor2ego on cams.
Keeps gt_ego_fut_* as-is (10 steps @ 2Hz from shared Phenikaa protocol).

Does NOT train — run anytime on CPU.

Example:
  PYTHONPATH=. python -m phenikaa_devkit.convert_phenikaa_infos_to_vad \\
    --src-dir outputs/phenikaa_ft_p2f5_2hz/infos \\
    --out-dir outputs/phenikaa_ft_p2f5_2hz/vad_infos
"""

from __future__ import annotations

import argparse
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm

from phenikaa_devkit.dataset import PhenikaaSequence, ts_to_us

HIS_TS = 2  # VAD native history steps (2 deltas over past_s)
PAST_S = 2.0


def _nearest(ts: np.ndarray, t: int) -> int:
    return int(np.argmin(np.abs(ts.astype(np.int64) - int(t))))


def _can_bus_from_pose(T: np.ndarray) -> np.ndarray:
    """18-dim BEVFormer/VAD can_bus: xyz + quat + zeros + yaw."""
    can = np.zeros(18, dtype=np.float64)
    can[:3] = T[:3, 3]
    q = Quaternion(matrix=T[:3, :3])
    can[3:7] = [q.w, q.x, q.y, q.z]
    yaw = math.atan2(T[1, 0], T[0, 0])
    can[-2] = yaw
    can[-1] = yaw / math.pi * 180.0
    return can


def _his_deltas(
    poses: list[np.ndarray],
    ts: np.ndarray,
    t0_us: int,
    past_s: float = PAST_S,
    his_ts: int = HIS_TS,
) -> np.ndarray:
    """(his_ts, 2) step deltas covering past_s ending at t0."""
    T0_inv = np.linalg.inv(poses[_nearest(ts, t0_us)])
    xs = np.zeros((his_ts + 1, 2), dtype=np.float64)
    for k in range(his_ts + 1):
        frac = k / his_ts
        target = t0_us - int(round((1.0 - frac) * past_s * 1e6))
        j = _nearest(ts, target)
        rel = T0_inv @ poses[j]
        xs[k] = rel[:2, 3]
    return (xs[1:] - xs[:-1]).astype(np.float32)


def _lcf_feat(ego_status: np.ndarray, fut0: np.ndarray, his_last: np.ndarray) -> np.ndarray:
    feat = np.zeros(9, dtype=np.float32)
    if ego_status is not None and len(ego_status) >= 9:
        feat[:2] = ego_status[6:8]
        feat[4] = ego_status[5]
        feat[7] = float(np.linalg.norm(ego_status[6:8]))
    else:
        v = his_last + fut0
        feat[7] = float(np.linalg.norm(v))
        feat[:2] = v
    feat[5:7] = [4.0, 1.8]
    return feat


def _quat_wxyz_from_R(R: np.ndarray) -> list[float]:
    M = np.asarray(R, dtype=np.float64).reshape(3, 3)
    # sensor calibrations can be slightly non-orthogonal — SVD-project then convert.
    u, _, vt = np.linalg.svd(M)
    M_orth = u @ vt
    if np.linalg.det(M_orth) < 0:
        u[:, -1] *= -1
        M_orth = u @ vt
    q = Quaternion(matrix=M_orth)
    return [float(q.w), float(q.x), float(q.y), float(q.z)]


def _enrich_cams(cams: dict, lidar2ego_q: list[float], lidar2ego_t: np.ndarray) -> dict:
    """Add sensor2ego_{rotation,translation} from sensor2lidar + lidar2ego."""
    l2e = np.eye(4, dtype=np.float64)
    l2e[:3, :3] = Quaternion(lidar2ego_q).rotation_matrix
    l2e[:3, 3] = np.asarray(lidar2ego_t, dtype=np.float64).reshape(3)
    out = {}
    for name, cam in cams.items():
        c = dict(cam)
        s2l = np.eye(4, dtype=np.float64)
        s2l[:3, :3] = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
        s2l[:3, 3] = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64).reshape(3)
        s2e = l2e @ s2l
        c["sensor2ego_rotation"] = _quat_wxyz_from_R(s2e[:3, :3])
        c["sensor2ego_translation"] = s2e[:3, 3].astype(np.float64)
        out[name] = c
    return out


def convert_split(src: Path, out: Path, data_root: Path) -> None:
    raw = pickle.load(src.open("rb"))
    infos_in = raw["infos"]
    out_infos: list[dict] = []
    cache: dict[tuple[str, str], tuple] = {}

    # First pass: temporal fields + VAD extras
    for info in tqdm(infos_in, desc=src.stem):
        ds, seq_id = info["dataset"], info["sequence_id"]
        key = (ds, seq_id)
        if key not in cache:
            seq = PhenikaaSequence(data_root, ds, seq_id)
            ego_ids = seq.frame_ids("ego_pose")
            ts = np.array([ts_to_us(f) for f in ego_ids], dtype=np.int64)
            poses = [seq.ego_pose(f) for f in ego_ids]
            cache[key] = (ts, poses)
        ts, poses = cache[key]
        t0 = int(info["timestamp"])
        T = poses[_nearest(ts, t0)]

        his = _his_deltas(poses, ts, t0)
        fut = np.asarray(info["gt_ego_fut_trajs"], dtype=np.float32)
        masks = np.asarray(info["gt_ego_fut_masks"], dtype=np.float32)
        cmd = np.asarray(info["gt_ego_fut_cmd"], dtype=np.float32)
        status = np.asarray(info.get("ego_status", np.zeros(10)), dtype=np.float32)

        l2e_q = info.get("lidar2ego_rotation", [1.0, 0.0, 0.0, 0.0])
        if isinstance(l2e_q, np.ndarray):
            l2e_q = l2e_q.reshape(-1).tolist()
        l2e_t = np.asarray(info.get("lidar2ego_translation", np.zeros(3)), dtype=np.float64)

        new = dict(info)
        new["can_bus"] = _can_bus_from_pose(T)
        new["gt_ego_his_trajs"] = his
        new["ego_his_trajs"] = his
        new["gt_ego_fut_trajs"] = fut
        new["gt_ego_fut_masks"] = masks
        new["gt_ego_fut_cmd"] = cmd
        new["gt_ego_lcf_feat"] = _lcf_feat(
            status, fut[0] if len(fut) else np.zeros(2), his[-1] if len(his) else np.zeros(2)
        )
        new["fut_valid_flag"] = bool(masks.sum() > 0)
        new["cams"] = _enrich_cams(info["cams"], l2e_q, l2e_t)
        new["annotation"] = new.get("annotation", None)
        # stable scene id for temporal queue
        new["scene_token"] = str(info.get("scene_token") or f"{ds}__{seq_id}")
        new["token"] = str(info.get("token") or f"{new['scene_token']}_{info.get('frame_id')}")
        out_infos.append(new)

    # Second pass: prev / next / frame_idx within each scene (time-sorted)
    by_scene: dict[str, list[int]] = defaultdict(list)
    for i, info in enumerate(out_infos):
        by_scene[info["scene_token"]].append(i)
    for idxs in by_scene.values():
        idxs.sort(key=lambda i: int(out_infos[i]["timestamp"]))
        for fi, i in enumerate(idxs):
            out_infos[i]["frame_idx"] = fi
            out_infos[i]["prev"] = out_infos[idxs[fi - 1]]["token"] if fi > 0 else ""
            out_infos[i]["next"] = (
                out_infos[idxs[fi + 1]]["token"] if fi + 1 < len(idxs) else ""
            )

    meta = dict(raw.get("metadata", {}))
    meta["format"] = "vad_temporal_phenikaa"
    meta["his_ts"] = HIS_TS
    meta["past_s"] = PAST_S
    meta["ego_fut_ts"] = int(out_infos[0]["gt_ego_fut_trajs"].shape[0]) if out_infos else 10
    payload = {"infos": out_infos, "metadata": meta}
    out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(payload, out.open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[wrote] {out} n={len(out_infos)} fut_ts={meta['ego_fut_ts']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src-dir",
        type=Path,
        default=Path(
            "/media/server-03/8TB_03/PHENIKAA DATASET/outputs/phenikaa_ft_p2f5_2hz/infos"
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "/media/server-03/8TB_03/PHENIKAA DATASET/outputs/phenikaa_ft_p2f5_2hz/vad_infos"
        ),
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/media/server-03/8TB_03/11_11_2026_All_Sequences"),
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        src = args.src_dir / f"phenikaa_infos_{split}.pkl"
        if not src.is_file():
            print(f"[skip] missing {src}")
            continue
        convert_split(
            src,
            args.out_dir / f"phenikaa_vad_infos_temporal_{split}.pkl",
            args.root,
        )


if __name__ == "__main__":
    main()
