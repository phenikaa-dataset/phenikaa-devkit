#!/usr/bin/env python3
"""Build SparseDrive-style infos for Phenikaa sequences.

Protocol (default / FT v2):
  - past 2s / future 5s @ 2 Hz  → ego_his (4,2) + gt_ego_fut (10,2)
  - agent futures @ 2 Hz (12 steps x 0.5s, track-ID linked)
  - keyframe stride 0.5s
  - t0 in [past_s, ~20s] on 20s sensor / 25s ego_pose
  - GT from SLAM ego_pose (past XY + future deltas in ego frame at t0)

Example:
  PYTHONPATH=. python -m phenikaa_devkit.build_sparsedrive_phenikaa_infos \\
    --split-dir outputs/seq_distribution/DATA_SPLIT \\
    --out-dir /media/z/SSD_4T_11/phenikaa_sparsedrive_infos
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm

from phenikaa_devkit.dataset import PhenikaaDataset, PhenikaaSequence, ts_to_us

# SparseDrive / nuScenes camera order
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

LABEL_TO_NUSC = {
    "Car": "car",
    "L2_Vehicle": "truck",
    "Pedestrian": "pedestrian",
    "Rider": "motorcycle",
    "Traffic_cone": "traffic_cone",
    "Cyclist": "bicycle",
    "Bicycle": "bicycle",
}

PAST_S = 2.0
FUTURE_S = 5.0
TRAJ_HZ = 2.0
STRIDE_S = 0.5
SENSOR_HZ = 10.0
EGO_FUT_TS = int(round(FUTURE_S * TRAJ_HZ))  # 10 @ 2Hz
EGO_HIS_TS = int(round(PAST_S * TRAJ_HZ))  # 4 @ 2Hz


def _rot_to_quat_wxyz(R: np.ndarray) -> list[float]:
    q = Quaternion(matrix=R[:3, :3])
    return [float(q.w), float(q.x), float(q.y), float(q.z)]


def _nearest_idx(ts_us: np.ndarray, target_us: int) -> int:
    return int(np.argmin(np.abs(ts_us.astype(np.int64) - int(target_us))))


def _parse_labels(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return gt_boxes (N,7), names (N,), velocity (N,2), track_ids (N,)."""
    empty = (
        np.zeros((0, 7), dtype=np.float32),
        np.zeros((0,), dtype=object),
        np.zeros((0, 2), dtype=np.float32),
        np.zeros((0,), dtype=np.int32),
    )
    if not path.is_file():
        return empty
    boxes = []
    names = []
    track_ids = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        x, y, z, l, w, h, yaw = map(float, parts[:7])
        cls = parts[7]
        mapped = LABEL_TO_NUSC.get(cls)
        if mapped is None:
            continue
        tid = int(float(parts[8])) if len(parts) >= 9 else -1
        boxes.append([x, y, z, l, w, h, yaw])
        names.append(mapped)
        track_ids.append(tid)
    if not boxes:
        return empty
    b = np.asarray(boxes, dtype=np.float32)
    n = np.asarray(names, dtype=object)
    tids = np.asarray(track_ids, dtype=np.int32)
    v = np.zeros((len(b), 2), dtype=np.float32)
    return b, n, v, tids


def _label_index_by_track(
    seq: PhenikaaSequence, frame_ids: list[str]
) -> dict[str, dict[int, np.ndarray]]:
    """frame_id -> {track_id: box(7,)} for collision / agent futures."""
    out: dict[str, dict[int, np.ndarray]] = {}
    for fid in frame_ids:
        boxes, _names, _vel, tids = _parse_labels(seq.label_path(fid))
        by_tid: dict[int, np.ndarray] = {}
        for box, tid in zip(boxes, tids):
            if int(tid) < 0:
                continue
            by_tid[int(tid)] = box
        out[fid] = by_tid
    return out


def _agent_future_deltas(
    *,
    t0_us: int,
    tids: np.ndarray,
    boxes_t0: np.ndarray,
    label_by_frame: dict[str, dict[int, np.ndarray]],
    label_ids: list[str],
    label_ts: np.ndarray,
    poses: list[np.ndarray],
    pose_ts: np.ndarray,
    n_steps: int = 12,
    dt_s: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Agent futures as lidar-frame step deltas + masks + velocity.

    Positions are transformed into the ego/lidar frame at t0 so motion head
    / collision rescoring see consistent object trajectories.
    """
    n = len(boxes_t0)
    trajs = np.zeros((n, n_steps, 2), dtype=np.float32)
    masks = np.zeros((n, n_steps), dtype=np.float32)
    vel = np.zeros((n, 2), dtype=np.float32)
    if n == 0:
        return trajs, masks, vel

    i0 = _nearest_idx(pose_ts, t0_us)
    T0_inv = np.linalg.inv(poses[i0])

    def _xy_in_t0(fid: str, tid: int) -> np.ndarray | None:
        box = label_by_frame.get(fid, {}).get(int(tid))
        if box is None:
            return None
        j = _nearest_idx(pose_ts, ts_to_us(fid))
        Tw = poses[j]
        xyz1 = np.array([box[0], box[1], box[2], 1.0], dtype=np.float64)
        rel = T0_inv @ Tw @ xyz1
        return rel[:2]

    for i, tid in enumerate(tids.tolist()):
        if int(tid) < 0:
            continue
        xy = np.zeros((n_steps + 1, 2), dtype=np.float64)
        xy[0] = boxes_t0[i, :2]
        valid = 0
        for k in range(1, n_steps + 1):
            target = t0_us + int(round(k * dt_s * 1e6))
            if target > int(label_ts[-1]):
                break
            li = _nearest_idx(label_ts, target)
            pt = _xy_in_t0(label_ids[li], int(tid))
            if pt is None:
                break
            xy[k] = pt
            valid = k
        if valid == 0:
            continue
        deltas = (xy[1 : valid + 1] - xy[:valid]).astype(np.float32)
        trajs[i, :valid] = deltas
        masks[i, :valid] = 1.0
        # approx velocity from first valid step (m/s)
        vel[i] = deltas[0] / dt_s
    return trajs, masks, vel


def _ego_future_deltas(
    poses: list[np.ndarray],
    ts_us: np.ndarray,
    t0_us: int,
    n_steps: int,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(n_steps,2) step deltas + masks in ego frame at t0 (x-forward)."""
    i0 = _nearest_idx(ts_us, t0_us)
    T0_inv = np.linalg.inv(poses[i0])
    xy = np.zeros((n_steps + 1, 2), dtype=np.float64)
    masks = np.zeros((n_steps,), dtype=np.float32)
    for k in range(1, n_steps + 1):
        target = t0_us + int(round(k * dt_s * 1e6))
        if target > int(ts_us[-1]):
            break
        j = _nearest_idx(ts_us, target)
        rel = T0_inv @ poses[j]
        xy[k] = rel[:2, 3]
        masks[k - 1] = 1.0
    deltas = (xy[1:] - xy[:-1]).astype(np.float32)
    return deltas, masks


def _ego_past_xy(
    poses: list[np.ndarray],
    ts_us: np.ndarray,
    t0_us: int,
    n_steps: int,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Past ego XY in t0 frame: times t0-n*dt … t0-dt → (n_steps, 2) + masks.

    Ordered oldest → newest (t0-past … t0-dt). Used as explicit history input.
    """
    i0 = _nearest_idx(ts_us, t0_us)
    T0_inv = np.linalg.inv(poses[i0])
    xy = np.zeros((n_steps, 2), dtype=np.float32)
    masks = np.zeros((n_steps,), dtype=np.float32)
    t_min = int(ts_us[0])
    for k in range(n_steps):
        # k=0 → oldest = t0 - n_steps*dt; k=n_steps-1 → t0 - dt
        lag = n_steps - k
        target = t0_us - int(round(lag * dt_s * 1e6))
        if target < t_min:
            continue
        j = _nearest_idx(ts_us, target)
        rel = T0_inv @ poses[j]
        xy[k] = rel[:2, 3].astype(np.float32)
        masks[k] = 1.0
    return xy, masks


def _cmd_from_cum(deltas: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """nuScenes SparseDrive cmd: [right, left, straight]."""
    if masks.sum() < 1:
        return np.array([0, 0, 1], dtype=np.float32)
    cum = deltas[masks > 0].sum(axis=0)
    if cum[1] <= -2.0:  # Phenikaa y-left; SparseDrive uses lidar x-right-ish from nuScenes
        # Match converter: final x >= 2 => right; using lateral in ego:
        # Our ego: x forward, y left. Right turn => negative y.
        return np.array([1, 0, 0], dtype=np.float32)  # right
    if cum[1] >= 2.0:
        return np.array([0, 1, 0], dtype=np.float32)  # left
    return np.array([0, 0, 1], dtype=np.float32)


def _ego_status(poses: list[np.ndarray], ts_us: np.ndarray, t0_us: int) -> np.ndarray:
    i = _nearest_idx(ts_us, t0_us)
    i0 = max(0, i - 1)
    i1 = min(len(poses) - 1, i + 1)
    dt = max(1e-3, (int(ts_us[i1]) - int(ts_us[i0])) * 1e-6)
    T_inv = np.linalg.inv(poses[i])
    d = poses[i1][:3, 3] - poses[i0][:3, 3]
    v = (T_inv[:3, :3] @ d) / dt
    yaw0 = math.atan2(poses[i0][1, 0], poses[i0][0, 0])
    yaw1 = math.atan2(poses[i1][1, 0], poses[i1][0, 0])
    dyaw = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi
    status = np.zeros(10, dtype=np.float32)
    status[3:6] = [0.0, 0.0, dyaw / dt]
    status[6:9] = v.astype(np.float32)
    return status


def _build_cams(
    seq: PhenikaaSequence,
    frame_id: str,
    extr: dict[str, np.ndarray],
    Ks: dict[str, tuple[np.ndarray, tuple[int, int]]],
) -> dict:
    cams = {}
    for nusc_cam in NUSC_CAM_ORDER:
        cam = PHENIKAA_CAM_BY_NUSC[nusc_cam]
        path = seq.camera_path(cam, frame_id)
        K, _wh = Ks[cam]
        c2e = extr[cam]
        cams[nusc_cam] = {
            "data_path": str(path.resolve()),
            "type": nusc_cam,
            "sample_data_token": f"{seq.dataset}/{seq.sequence_id}/{frame_id}/{nusc_cam}",
            "sensor2lidar_rotation": c2e[:3, :3].astype(np.float64),
            "sensor2lidar_translation": c2e[:3, 3].astype(np.float64),
            "cam_intrinsic": K.astype(np.float64),
            "timestamp": ts_to_us(frame_id),
        }
    return cams


def process_sequence(args: tuple) -> list[dict]:
    (
        root,
        calib_dir,
        dataset,
        sequence_id,
        split_name,
        past_s,
        future_s,
        traj_hz,
        stride_s,
    ) = args
    root = Path(root)
    ds = PhenikaaDataset(root, calib_dir=calib_dir)
    seq = PhenikaaSequence(root, dataset, sequence_id)
    try:
        lidar_ids = seq.frame_ids("lidar")
        ego_ids = seq.frame_ids("ego_pose")
        try:
            label_ids = seq.frame_ids("label")
        except FileNotFoundError:
            label_ids = []
    except FileNotFoundError:
        return []
    if len(lidar_ids) < 10 or len(ego_ids) < 10:
        return []

    extr = ds.load_camera_to_ego()
    Ks = {cam: ds.camera_K(cam) for cam in PHENIKAA_CAM_BY_NUSC.values()}

    lidar_ts = np.array([ts_to_us(f) for f in lidar_ids], dtype=np.int64)
    ego_ts = np.array([ts_to_us(f) for f in ego_ids], dtype=np.int64)
    ego_poses = [seq.ego_pose(f) for f in ego_ids]
    if not label_ids:
        label_ids = [fid for fid in lidar_ids if seq.label_path(fid).is_file()]
    label_ts = np.array([ts_to_us(f) for f in label_ids], dtype=np.int64)
    label_by_frame = _label_index_by_track(seq, label_ids) if label_ids else {}

    t_sensor0 = int(lidar_ts[0])
    t_sensor1 = int(lidar_ts[-1])
    t_ego1 = int(ego_ts[-1])

    # t0 window: need past_s of sensor + future_s of ego
    t0_min = t_sensor0 + int(round(past_s * 1e6))
    t0_max = min(t_sensor1, t_ego1 - int(round(future_s * 1e6)))
    if t0_max < t0_min:
        return []

    n_fut = int(round(future_s * traj_hz))
    n_his = int(round(past_s * traj_hz))
    dt_traj = 1.0 / traj_hz
    stride_us = int(round(stride_s * 1e6))

    infos = []
    t0 = t0_min
    while t0 <= t0_max:
        li = _nearest_idx(lidar_ts, t0)
        frame_id = lidar_ids[li]
        # ensure cameras exist
        try:
            for cam in PHENIKAA_CAM_BY_NUSC.values():
                seq.camera_path(cam, frame_id)
        except FileNotFoundError:
            t0 += stride_us
            continue

        T = ego_poses[_nearest_idx(ego_ts, ts_to_us(frame_id))]
        t0_us = ts_to_us(frame_id)
        deltas, masks = _ego_future_deltas(
            ego_poses, ego_ts, t0_us, n_fut, dt_traj
        )
        if float(masks.sum()) < n_fut * 0.8:
            t0 += stride_us
            continue
        his_xy, his_masks = _ego_past_xy(
            ego_poses, ego_ts, t0_us, n_his, dt_traj
        )
        if float(his_masks.sum()) < n_his * 0.8:
            t0 += stride_us
            continue

        gt_boxes, gt_names, _gt_vel0, gt_tids = _parse_labels(seq.label_path(frame_id))
        n = len(gt_boxes)
        agent_trajs, agent_masks, gt_vel = _agent_future_deltas(
            t0_us=ts_to_us(frame_id),
            tids=gt_tids,
            boxes_t0=gt_boxes,
            label_by_frame=label_by_frame,
            label_ids=label_ids,
            label_ts=label_ts,
            poses=ego_poses,
            pose_ts=ego_ts,
            n_steps=12,
            dt_s=0.5,
        )
        # Stable instance ids from dataset track ids when present.
        if n and (gt_tids >= 0).any():
            instance_inds = gt_tids.astype(np.int32)
        else:
            instance_inds = np.arange(n, dtype=np.int32)
        info = {
            "token": f"{dataset}/{sequence_id}/{frame_id}",
            "frame_id": frame_id,
            "dataset": dataset,
            "sequence_id": sequence_id,
            "split": split_name,
            "sample_idx": len(infos),
            "timestamp": int(ts_to_us(frame_id)),
            "scene_token": f"{dataset}/{sequence_id}",
            "map_location": "phenikaa",
            "lidar_path": str((seq.path / "lidar" / f"{frame_id}.laz").resolve()),
            "sweeps": [],
            "cams": _build_cams(seq, frame_id, extr, Ks),
            "lidar2ego_translation": np.zeros(3, dtype=np.float64),
            "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
            "ego2global_translation": T[:3, 3].astype(np.float64),
            "ego2global_rotation": _rot_to_quat_wxyz(T),
            "gt_boxes": gt_boxes,
            "gt_names": gt_names,
            "gt_velocity": gt_vel,
            "num_lidar_pts": np.ones((n,), dtype=np.int32),
            "num_radar_pts": np.zeros((n,), dtype=np.int32),
            "valid_flag": np.ones((n,), dtype=bool),
            "instance_inds": instance_inds,
            "gt_agent_fut_trajs": agent_trajs,
            "gt_agent_fut_masks": agent_masks,
            "gt_ego_fut_trajs": deltas,
            "gt_ego_fut_masks": masks,
            "gt_ego_fut_cmd": _cmd_from_cum(deltas, masks),
            "ego_status": _ego_status(ego_poses, ego_ts, t0_us),
            "map_annos": {0: [], 1: [], 2: []},  # empty map
            "ego_his_trajs": his_xy,  # (n_his, 2) XY in ego frame at t0
            "ego_his_masks": his_masks,
            "ann_info_meta": {
                "past_s": past_s,
                "future_s": future_s,
                "traj_hz": traj_hz,
                "stride_s": stride_s,
                "ego_fut_ts": n_fut,
                "ego_his_ts": n_his,
                "agent_fut_ts": 12,
                "agent_fut_dt_s": 0.5,
                "objects_from_labels": True,
            },
        }
        infos.append(info)
        t0 += stride_us
    return infos


def _read_split(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ds, seq = line.split("/", 1)
        rows.append((ds, seq))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/media/server-03/8TB_03/11_11_2026_All_Sequences"),
    )
    ap.add_argument(
        "--calib",
        type=Path,
        default=Path(
            "/media/server-03/8TB_03/PHENIKAA DATASET/Tutorials/Calib_Information"
        ),
    )
    ap.add_argument(
        "--split-dir",
        type=Path,
        default=Path(
            "/media/server-03/8TB_03/PHENIKAA DATASET/outputs/seq_distribution/DATA_SPLIT"
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "/media/server-03/8TB_03/PHENIKAA DATASET/outputs/phenikaa_ft_p2f5_2hz/infos"
        ),
    )
    ap.add_argument("--workers", type=int, default=max(1, (os_cpu := __import__("os").cpu_count() or 8) - 2))
    ap.add_argument("--past-s", type=float, default=PAST_S)
    ap.add_argument("--future-s", type=float, default=FUTURE_S)
    ap.add_argument("--traj-hz", type=float, default=TRAJ_HZ)
    ap.add_argument("--stride-s", type=float, default=STRIDE_S)
    ap.add_argument("--max-sequences", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": "phenikaa-v1",
        "protocol": {
            "past_s": args.past_s,
            "future_s": args.future_s,
            "traj_hz": args.traj_hz,
            "stride_s": args.stride_s,
            "ego_fut_ts": int(round(args.future_s * args.traj_hz)),
            "ego_his_ts": int(round(args.past_s * args.traj_hz)),
            "t0_window_s": [args.past_s, None],
            "gt": "ego_pose_SLAM",
            "note": "past XY @2Hz as ego_his_trajs; future step-deltas as gt_ego_fut_trajs",
        },
    }

    for split_name, fname in (("train", "Train.txt"), ("val", "Val.txt"), ("test", "Test.txt")):
        split_path = args.split_dir / fname
        pairs = _read_split(split_path)
        if args.max_sequences > 0:
            pairs = pairs[: args.max_sequences]
        jobs = [
            (
                str(args.root),
                str(args.calib),
                ds,
                seq,
                split_name,
                args.past_s,
                args.future_s,
                args.traj_hz,
                args.stride_s,
            )
            for ds, seq in pairs
        ]
        infos: list[dict] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_sequence, j) for j in jobs]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"infos-{split_name}"):
                infos.extend(fut.result())
        infos.sort(key=lambda x: (x["scene_token"], x["timestamp"]))
        prev_scene = None
        for i, info in enumerate(infos):
            info["sample_idx"] = i
            # NuScenes3DDataset uses empty sweeps to mark a new sequence.
            if info["scene_token"] == prev_scene:
                info["sweeps"] = [{"time_lag": 0.0, "token": "prev"}]
            else:
                info["sweeps"] = []
                prev_scene = info["scene_token"]
        out = {"infos": infos, "metadata": {**meta, "split": split_name, "n_sequences": len(pairs)}}
        out_path = args.out_dir / f"phenikaa_infos_{split_name}.pkl"
        with out_path.open("wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[wrote] {out_path}  n_infos={len(infos)}  n_seq={len(pairs)}")

    # plan anchors: interpolate nuScenes 6-step -> 20-step
    src = Path(__file__).resolve().parents[1] / "methods/SparseDrive/data/kmeans/kmeans_plan_6.npy"
    if src.is_file():
        a = np.load(src)  # (3,6,6,2)
        n_new = int(round(args.future_s * args.traj_hz))
        t_old = np.linspace(0, 1, a.shape[2])
        t_new = np.linspace(0, 1, n_new)
        out_a = np.zeros((a.shape[0], a.shape[1], n_new, 2), dtype=np.float32)
        for c in range(a.shape[0]):
            for m in range(a.shape[1]):
                for d in range(2):
                    out_a[c, m, :, d] = np.interp(t_new, t_old, a[c, m, :, d])
        apath = args.out_dir / f"kmeans_plan_{a.shape[1]}_{n_new}.npy"
        np.save(apath, out_a)
        # also copy into SparseDrive data/kmeans for config relative path
        dst = Path(__file__).resolve().parents[1] / "methods/SparseDrive/data/kmeans" / apath.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, out_a)
        print(f"[wrote] plan anchors {out_a.shape} -> {apath} and {dst}")


if __name__ == "__main__":
    main()
