#!/usr/bin/env python3
"""Open-loop L2 + collision rate (UniAD / SparseDrive protocol) for Phenikaa preds.

Table-style reporting (like planning papers Table VI / VAD planning table):
  L2 (m) and Collision (%) at 1s / 2s / 3s / 4s / 5s / Avg

Collision uses GT future boxes (label/*.txt) transformed into ego frame at t0.
Ego frame origin = rear-axle center projected to ground (x-forward, y-left).
Default check = **hood/mui only** (front-axle→bumper) and object center must
lie in the front corridor — full-body IoU falsely flagged adjacent Riders/Cars
as GT crashes (~12%). obj_box_col can still exclude GT-collision timesteps.

Example:
  conda activate sparsedrive
  PYTHONPATH=. python -m phenikaa_devkit.eval_planning_l2_collision \\
    --dataset DATASET_20251024_150814_analyst
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from phenikaa_devkit.dataset import PhenikaaSequence, ts_to_us
from phenikaa_devkit.eval_ade_fde import (
    gt_future_xy_ego,
    map_pred_axis,
    resample_traj_time,
)

try:
    from shapely.geometry import Polygon
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "shapely is required (use sparsedrive env). "
        f"ImportError: {e}"
    ) from e

# (name, pred_json, axis, dt_src_s) — dt_src is model output step; resampled to eval dt
METHODS = (
    ("sparsedrive_base", "predictions_sparsedrive_base.json", "y_-x", 0.5),
    ("sparsedrive_ft", "predictions_sparsedrive_ft.json", "xy", 0.5),
    ("sparsedrive", "predictions_sparsedrive.json", "y_-x", 0.5),
    ("diffusiondrive", "predictions_diffusiondrive.json", "y_-x", 0.5),
    ("vad_tiny", "predictions_vad_tiny.json", "y_-x", 0.5),
    ("vad_tiny_ft", "predictions_vad_tiny_ft.json", "xy", 0.5),
    ("ssr", "predictions_ssr.json", "y_-x", 0.5),
    ("prix", "predictions_prix.json", "xy", 0.5),
    ("fpd_drive", "predictions_fpd_drive.json", "xy", 0.5),
    ("drivor", "predictions_drivor.json", "xy", 0.5),
)

# Phenikaa ego (rear-axle origin on ground), footprint for collision:
#   From rear axle: x in [-rear_oh, +(wheel_base+front_oh)] = [-0.946, +3.804]
#   y in ±W/2 = ±0.967  → box 4.750 × 1.934 (not +4.75 from origin)
EGO_REAR_OVERHANG = 0.946
EGO_FRONT_OVERHANG = 0.854
EGO_WHEEL_BASE = 2.95
EGO_WHEEL_TREAD = 1.654  # reference only; collision W set explicitly below
EGO_LEFT_OVERHANG = 0.140  # so left+tread+right ≈ 1.934 if needed elsewhere
EGO_RIGHT_OVERHANG = 0.140
EGO_L = EGO_REAR_OVERHANG + EGO_WHEEL_BASE + EGO_FRONT_OVERHANG  # 4.750
EGO_W = 1.934  # half-width 0.967 (user-specified footprint)
EGO_H = 2.040
EGO_LWH = (EGO_L, EGO_W, EGO_H)
# geometric center ahead of rear-axle: front at +3.804, rear at -0.946
EGO_REAR_AXLE_TO_CENTER = 0.5 * EGO_L - EGO_REAR_OVERHANG  # 1.429
EGO_FRONT_FROM_REAR_AXLE = EGO_WHEEL_BASE + EGO_FRONT_OVERHANG  # 3.804

LABEL_KEEP = {
    "Car",
    "L2_Vehicle",
    "Pedestrian",
    "Rider",
    "Traffic_cone",
    "Cyclist",
    "Bicycle",
}


def _box3d_bev_corners(boxes: np.ndarray) -> np.ndarray:
    """boxes (N,7)=[x,y,z,l,w,h,yaw] -> (N,4,2) BEV corners (bottom rectangle)."""
    if boxes.size == 0:
        return np.zeros((0, 4, 2), dtype=np.float64)
    # Match SparseDrive box3d_to_corners with W,L,H indices on [l,w,h] storage:
    # local dims (l, w) then rotate by yaw.
    corners_norm = np.array(
        [[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]], dtype=np.float64
    )
    # SparseDrive uses indices [0,3,7,4] of 3D corners ≈ this BEV order after W/L mapping
    # Using length along local-x, width along local-y (same as l at W-slot, w at L-slot).
    dims = boxes[:, 3:5].astype(np.float64)  # l, w
    local = corners_norm[None, :, :] * dims[:, None, :]
    c = np.cos(boxes[:, 6])
    s = np.sin(boxes[:, 6])
    rot = np.stack(
        [np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)],
        axis=-2,
    )  # (N,2,2)
    xy = (rot @ local.transpose(0, 2, 1)).transpose(0, 2, 1)
    xy += boxes[:, None, :2]
    return xy


def _hood_polygon(xy: np.ndarray, yaw: float) -> Polygon:
    """BEV polygon of the hood/mui: front-axle → front bumper, full track width."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    half_w = 0.5 * EGO_W
    x0 = EGO_WHEEL_BASE
    x1 = EGO_WHEEL_BASE + EGO_FRONT_OVERHANG
    local = np.array(
        [[x0, -half_w], [x0, half_w], [x1, half_w], [x1, -half_w]],
        dtype=np.float64,
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = local @ rot.T + np.asarray(xy, dtype=np.float64)
    return Polygon([(float(p[0]), float(p[1])) for p in world])


def _to_body(px: float, py: float, xy: np.ndarray, yaw: float) -> tuple[float, float]:
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = px - float(xy[0])
    dy = py - float(xy[1])
    return c * dx + s * dy, -s * dx + c * dy


def check_collision(
    ego_xy: np.ndarray,
    yaw: float,
    boxes: np.ndarray,
    *,
    mode: str = "hood_front",
) -> bool:
    """Collision test in rear-axle ego frame.

    mode:
      - ``hood_front`` (default): hood/mui polygon ∩ object, and object center
        must lie in the front corridor (x≥wheel_base, |y|≤W/2+0.15). Ignores
        adjacent-lane / rear grazes that made GT look like ~12% crashes.
      - ``full``: full vehicle box (rear overhang → bumper), UniAD-style.
    """
    if boxes.shape[0] == 0:
        return False
    xy = np.asarray(ego_xy, dtype=np.float64)[:2]
    if mode == "full":
        ego = np.array(
            [
                xy[0] + EGO_REAR_AXLE_TO_CENTER * math.cos(yaw),
                xy[1] + EGO_REAR_AXLE_TO_CENTER * math.sin(yaw),
                0.0,
                EGO_L,
                EGO_W,
                EGO_H,
                yaw,
            ],
            dtype=np.float64,
        )
        ego_poly = Polygon(
            [(float(p[0]), float(p[1])) for p in _box3d_bev_corners(ego[None])[0]]
        )
        for corners in _box3d_bev_corners(boxes):
            poly = Polygon([(float(p[0]), float(p[1])) for p in corners])
            if ego_poly.intersects(poly):
                return True
        return False

    # hood_front
    hood = _hood_polygon(xy, yaw)
    half_w = 0.5 * EGO_W + 0.15
    for b, corners in zip(boxes, _box3d_bev_corners(boxes)):
        poly = Polygon([(float(p[0]), float(p[1])) for p in corners])
        if not hood.intersects(poly):
            continue
        xb, yb = _to_body(float(b[0]), float(b[1]), xy, yaw)
        if xb >= EGO_WHEEL_BASE and abs(yb) <= half_w:
            return True
    return False


def get_yaw(traj: np.ndarray) -> np.ndarray:
    """traj (T,2) absolute ego-frame waypoints -> yaw (T,).

    Phenikaa ego is x-forward; near-stationary default yaw = 0 (not nuScenes pi/2).
    """
    start, end = traj[0], traj[-1]
    if float(np.linalg.norm(end - start)) < 0.5:
        return np.zeros((traj.shape[0],), dtype=np.float64)
    zeros = np.zeros((1, 2), dtype=np.float64)
    cat = np.concatenate([zeros, traj], axis=0)
    yaw = np.zeros(traj.shape[0] + 1, dtype=np.float64)
    yaw[1:-1] = np.arctan2(cat[2:, 1] - cat[:-2, 1], cat[2:, 0] - cat[:-2, 0])
    yaw[-1] = math.atan2(cat[-1, 1] - cat[-2, 1], cat[-1, 0] - cat[-2, 0])
    return yaw[1:]


def _parse_label_boxes(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.zeros((0, 7), dtype=np.float64)
    boxes = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        cls = parts[7]
        if cls not in LABEL_KEEP:
            continue
        x, y, z, l, w, h, yaw = map(float, parts[:7])
        boxes.append([x, y, z, l, w, h, yaw])
    if not boxes:
        return np.zeros((0, 7), dtype=np.float64)
    return np.asarray(boxes, dtype=np.float64)


def _nearest_name(names: list[str], ts: np.ndarray, target_us: int) -> str | None:
    if len(names) == 0:
        return None
    j = int(np.argmin(np.abs(ts.astype(np.int64) - int(target_us))))
    return names[j]


def _full_ego_polygon_at_origin() -> Polygon:
    """Full vehicle BEV at rear-axle origin (x-forward)."""
    ego = np.array(
        [EGO_REAR_AXLE_TO_CENTER, 0.0, 0.0, EGO_L, EGO_W, EGO_H, 0.0],
        dtype=np.float64,
    )
    return Polygon(
        [(float(p[0]), float(p[1])) for p in _box3d_bev_corners(ego[None])[0]]
    )


def filter_boxes_overlapping_ego(boxes: np.ndarray) -> np.ndarray:
    """Drop labels that already intersect the ego body in the *native* rear-axle frame.

    At time t_k the human ego is at the origin of that frame. Any label∩ego is
    annotation noise (rider/ped box drawn into the vehicle), not a crash — the
    driver trajectory cannot collide with itself. Removing them makes GT col = 0
    and avoids counting the same false labels against predictions.
    """
    if boxes.shape[0] == 0:
        return boxes
    ego_poly = _full_ego_polygon_at_origin()
    keep = []
    for b in boxes:
        poly = Polygon(
            [(float(p[0]), float(p[1])) for p in _box3d_bev_corners(b[None])[0]]
        )
        if not ego_poly.intersects(poly):
            keep.append(b)
    if not keep:
        return np.zeros((0, 7), dtype=np.float64)
    return np.asarray(keep, dtype=np.float64)


def future_boxes_in_t0(
    seq: PhenikaaSequence,
    frame_id: str,
    n_steps: int,
    dt_s: float,
) -> list[np.ndarray] | None:
    """Boxes at each future time, expressed in ego frame at t0.

    Pipeline per step k (object at time t0+(k+1)*dt, as recorded):
      1) load label in native rear-axle frame at that future stamp
      2) drop boxes overlapping ego@origin (label noise; GT cannot crash)
      3) SE(3) transform into t0 ego frame via ego_pose(t_future)
    """
    label_dir = seq.path / "label"
    if not label_dir.is_dir():
        return None
    label_names = sorted(
        (p.stem for p in label_dir.glob("*.txt")),
        key=ts_to_us,
    )
    if not label_names:
        return None
    label_ts = np.array([ts_to_us(n) for n in label_names], dtype=np.int64)

    try:
        T0 = seq.ego_pose(frame_id)
    except FileNotFoundError:
        ego_names = seq.frame_ids("ego_pose")
        if not ego_names:
            return None
        ego_ts = np.array([ts_to_us(n) for n in ego_names], dtype=np.int64)
        near = _nearest_name(ego_names, ego_ts, ts_to_us(frame_id))
        if near is None:
            return None
        T0 = seq.ego_pose(near)
        frame_id = near
    T0_inv = np.linalg.inv(T0)
    t0_us = ts_to_us(frame_id)

    ego_names = seq.frame_ids("ego_pose")
    ego_name_set = set(ego_names)
    ego_ts = np.array([ts_to_us(n) for n in ego_names], dtype=np.int64)

    out: list[np.ndarray] = []
    for k in range(n_steps):
        target_us = t0_us + int(round((k + 1) * dt_s * 1e6))
        lab = _nearest_name(label_names, label_ts, target_us)
        if lab is None:
            out.append(np.zeros((0, 7), dtype=np.float64))
            continue
        pose_name = lab if lab in ego_name_set else _nearest_name(
            ego_names, ego_ts, ts_to_us(lab)
        )
        if pose_name is None:
            out.append(np.zeros((0, 7), dtype=np.float64))
            continue
        if abs(int(ts_to_us(lab)) - target_us) > int(round(dt_s * 1e6)):
            out.append(np.zeros((0, 7), dtype=np.float64))
            continue
        # Native rear-axle frame at future time (= where GT ego sits)
        boxes = filter_boxes_overlapping_ego(_parse_label_boxes(seq.label_path(lab)))
        if boxes.shape[0] == 0:
            out.append(boxes)
            continue
        T_fut = seq.ego_pose(pose_name)
        T_fut2cur = T0_inv @ T_fut
        R = T_fut2cur[:3, :3]
        t = T_fut2cur[:3, 3]
        center = boxes[:, :3] @ R.T + t
        yaw_vec = np.stack([np.cos(boxes[:, 6]), np.sin(boxes[:, 6])], axis=-1)
        yaw_vec = yaw_vec @ R[:2, :2].T
        yaw = np.arctan2(yaw_vec[:, 1], yaw_vec[:, 0])
        cur = boxes.copy()
        cur[:, :3] = center
        cur[:, 6] = yaw
        out.append(cur)
    return out


def gt_collision_flags_native(
    seq: PhenikaaSequence,
    frame_id: str,
    n_steps: int,
    dt_s: float,
    *,
    mode: str = "hood_front",
) -> np.ndarray | None:
    """GT collision in the *native* future ego frame (ego at origin).

    After filtering label∩ego noise this is identically False (human drove there).
    """
    label_dir = seq.path / "label"
    if not label_dir.is_dir():
        return None
    label_names = sorted(
        (p.stem for p in label_dir.glob("*.txt")),
        key=ts_to_us,
    )
    if not label_names:
        return None
    label_ts = np.array([ts_to_us(n) for n in label_names], dtype=np.int64)
    t0_us = ts_to_us(frame_id)
    flags = np.zeros((n_steps,), dtype=bool)
    for k in range(n_steps):
        target_us = t0_us + int(round((k + 1) * dt_s * 1e6))
        lab = _nearest_name(label_names, label_ts, target_us)
        if lab is None:
            continue
        if abs(int(ts_to_us(lab)) - target_us) > int(round(dt_s * 1e6)):
            continue
        boxes = filter_boxes_overlapping_ego(_parse_label_boxes(seq.label_path(lab)))
        flags[k] = check_collision(
            np.zeros(2, dtype=np.float64), 0.0, boxes, mode=mode
        )
    return flags


def coll_flags_for_traj(
    traj_xy: np.ndarray,
    fut_boxes: list[np.ndarray],
    *,
    mode: str = "hood_front",
    yaw: np.ndarray | None = None,
) -> np.ndarray:
    """traj_xy (T,2) in t0 rear-axle frame vs future objects also in t0 frame."""
    T = traj_xy.shape[0]
    if yaw is None:
        yaw = get_yaw(traj_xy)
    flags = np.zeros((T,), dtype=bool)
    for t in range(T):
        flags[t] = check_collision(traj_xy[t], float(yaw[t]), fut_boxes[t], mode=mode)
    return flags


def cumulative_horizon_means(
    per_step: np.ndarray, horizons_s: tuple[float, ...], dt_s: float
) -> dict[str, float]:
    """UniAD/SparseDrive report: at horizon H, mean of per-step metric over 1..H/dt."""
    out = {}
    for h in horizons_s:
        n = int(round(h / dt_s))
        if n <= 0 or n > len(per_step):
            continue
        out[f"{h:g}s"] = float(np.mean(per_step[:n]))
    return out


def eval_method(
    pred_root: Path,
    data_root: Path,
    dataset: str,
    fname: str,
    axis: str,
    horizons_s: tuple[float, ...],
    dt_s: float,
    gt_source: str,
    dt_src: float | None = None,
    *,
    collision_mode: str = "hood_front",
    flat_seq: bool = False,
    seq_index: dict[str, str] | None = None,
) -> dict:
    from phenikaa_devkit.pred_io import iter_pred_sequences

    n_steps = int(round(max(horizons_s) / dt_s))
    sum_l2 = np.zeros((n_steps,), dtype=np.float64)
    sum_col = np.zeros((n_steps,), dtype=np.float64)
    sum_gt_col = np.zeros((n_steps,), dtype=np.float64)
    n_eval = 0
    n_pred = 0
    n_skip_gt = 0
    n_skip_box = 0

    seq_list = iter_pred_sequences(
        pred_root,
        flat_seq=bool(flat_seq),
        seq_index=seq_index,
        dataset=dataset,
    )
    if not seq_list and flat_seq:
        seq_list = iter_pred_sequences(
            pred_root, flat_seq=False, dataset=dataset
        )

    for _dname, seq_id, seq_dir in seq_list:
        path = seq_dir / fname
        if not path.is_file():
            continue
        preds = json.loads(path.read_text())
        if not preds:
            continue
        seq = PhenikaaSequence(data_root, dataset, seq_id)
        for p in preds:
            n_pred += 1
            fid = p["frame_id"]
            pred_xy = map_pred_axis(p["trajectory_xy_m"], axis)
            gt = gt_future_xy_ego(
                seq, fid, n_steps, dt_s=dt_s, source=gt_source
            )
            if gt is None:
                n_skip_gt += 1
                continue
            src_dt = float(dt_s if dt_src is None else dt_src)
            pred_xy = resample_traj_time(
                pred_xy, dt_src=src_dt, dt_dst=dt_s, n_steps=n_steps
            )

            fut_boxes = future_boxes_in_t0(seq, fid, n_steps, dt_s)
            if fut_boxes is None:
                n_skip_box += 1
                continue

            # per-step L2
            l2 = np.linalg.norm(pred_xy - gt, axis=1)
            # GT: check in native future ego frame (ego@origin vs objects at that time).
            # After dropping label∩ego noise this is all-False (human cannot crash).
            gt_col = gt_collision_flags_native(
                seq, fid, n_steps, dt_s, mode=collision_mode
            )
            if gt_col is None:
                n_skip_box += 1
                continue
            pred_col = coll_flags_for_traj(
                pred_xy, fut_boxes, mode=collision_mode
            )
            # SparseDrive obj_box_col: exclude timesteps where GT also "collides"
            box_col = np.logical_and(pred_col, np.logical_not(gt_col))

            sum_l2 += l2
            sum_col += box_col.astype(np.float64)
            sum_gt_col += gt_col.astype(np.float64)
            n_eval += 1

    if n_eval == 0:
        return {
            "n_pred": n_pred,
            "n_eval": 0,
            "n_skip_gt": n_skip_gt,
            "n_skip_box": n_skip_box,
            "l2_m": {},
            "collision_pct": {},
            "gt_collision_pct": {},
        }

    mean_l2 = sum_l2 / n_eval
    mean_col = sum_col / n_eval
    mean_gt_col = sum_gt_col / n_eval
    l2_h = cumulative_horizon_means(mean_l2, horizons_s, dt_s)
    col_h = {
        k: 100.0 * v
        for k, v in cumulative_horizon_means(mean_col, horizons_s, dt_s).items()
    }
    gt_col_h = {
        k: 100.0 * v
        for k, v in cumulative_horizon_means(mean_gt_col, horizons_s, dt_s).items()
    }
    return {
        "n_pred": n_pred,
        "n_eval": n_eval,
        "n_skip_gt": n_skip_gt,
        "n_skip_box": n_skip_box,
        "per_step_l2_m": mean_l2.tolist(),
        "per_step_collision_rate": mean_col.tolist(),
        "l2_m": l2_h,
        "collision_pct": col_h,
        "gt_collision_pct": gt_col_h,
        "l2_avg_m": float(np.mean(list(l2_h.values()))) if l2_h else float("nan"),
        "collision_avg_pct": float(np.mean(list(col_h.values()))) if col_h else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/media/z/SSD_4T_11/11_11_2026_All_Sequences"),
    )
    ap.add_argument(
        "--pred-root",
        type=Path,
        default=Path("/media/z/SSD_4T_11/11_11_2026_All_Sequences_autoe2e_out"),
    )
    ap.add_argument("--dataset", default=None, help="one DATASET_* or all if omitted")
    ap.add_argument("--horizons", default="1,2,3,4,5")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--gt-source", default="slam")
    ap.add_argument(
        "--collision-mode",
        choices=("hood_front", "full"),
        default="hood_front",
        help="hood_front=mui only; full=full vehicle box (UniAD-style obj_box_col)",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--flat-seq",
        action="store_true",
        default=True,
        help="Preds stored as <pred-root>/<seq_id>/",
    )
    ap.add_argument("--no-flat-seq", action="store_false", dest="flat_seq")
    ap.add_argument("--seq-index", type=Path, default=None)
    args = ap.parse_args()

    from phenikaa_devkit.pred_io import iter_pred_sequences, load_seq_index

    horizons = tuple(float(x) for x in args.horizons.split(","))
    seq_index_path = args.seq_index
    if seq_index_path is None:
        for alt in (
            Path(args.pred_root) / "seq_index.json",
            Path(args.pred_root).parent / "seq_index.json",
            Path(args.pred_root).parent / "anchor" / "seq_index.json",
            Path(args.pred_root).parent.parent / "anchor" / "seq_index.json",
        ):
            if alt.is_file():
                seq_index_path = alt
                break
    seq_index = load_seq_index(seq_index_path)

    if args.dataset:
        datasets = [args.dataset]
    elif args.flat_seq and seq_index:
        datasets = sorted(set(seq_index.values()))
    else:
        datasets = sorted(
            p.name
            for p in args.pred_root.iterdir()
            if p.is_dir() and p.name.startswith("DATASET_")
        )
        if not datasets and args.flat_seq:
            # discover datasets from flat dirs
            rows = iter_pred_sequences(
                args.pred_root, flat_seq=True, seq_index=seq_index
            )
            datasets = sorted({d for d, _, _ in rows})

    report = {
        "protocol": "UniAD/SparseDrive open-loop L2 + obj_box_col",
        "collision_mode": args.collision_mode,
        "gt_source": args.gt_source,
        "dt_s": args.dt,
        "horizons_s": list(horizons),
        "ego_frame": "rear_axle_ground_xy_x_forward",
        "ego_lwh_m": list(EGO_LWH),
        "rear_axle_to_center_m": EGO_REAR_AXLE_TO_CENTER,
        "vehicle_params": {
            "wheel_base": EGO_WHEEL_BASE,
            "wheel_tread": EGO_WHEEL_TREAD,
            "front_overhang": EGO_FRONT_OVERHANG,
            "rear_overhang": EGO_REAR_OVERHANG,
            "left_overhang": EGO_LEFT_OVERHANG,
            "right_overhang": EGO_RIGHT_OVERHANG,
            "vehicle_height": EGO_H,
        },
        "datasets": {},
    }

    hlab = " ".join(f"{h:g}s" for h in horizons)
    print(
        f"\nL2 (m) ↓ and Collision (%) ↓ | mode={args.collision_mode} | "
        f"GT={args.gt_source} dt={args.dt}s | horizons {hlab} Avg\n"
    )

    for dname in datasets:
        print(f"=== {dname} ===")
        print(
            f"{'method':<16} {'n':>5} | "
            + " ".join(f"{'L2@'+str(int(h))+'s':>7}" for h in horizons)
            + f" {'L2Avg':>7} | "
            + " ".join(f"{'Col@'+str(int(h))+'s':>7}" for h in horizons)
            + f" {'ColAvg':>7}"
        )
        print("-" * 120)
        ds_rep = {}
        for name, fname, axis, dt_src in METHODS:
            m = eval_method(
                args.pred_root,
                args.data_root,
                dname,
                fname,
                axis,
                horizons,
                args.dt,
                args.gt_source,
                dt_src=dt_src,
                collision_mode=args.collision_mode,
                flat_seq=bool(args.flat_seq),
                seq_index=seq_index,
            )
            ds_rep[name] = {
                "pred_axis": axis,
                "dt_src_s": dt_src,
                "collision_mode": args.collision_mode,
                **m,
            }
            if m["n_eval"] == 0:
                print(f"{name:<16} {0:5d} | (no eval samples)")
                continue
            l2s = [m["l2_m"].get(f"{h:g}s", float("nan")) for h in horizons]
            cols = [m["collision_pct"].get(f"{h:g}s", float("nan")) for h in horizons]
            print(
                f"{name:<16} {m['n_eval']:5d} | "
                + " ".join(f"{x:7.3f}" for x in l2s)
                + f" {m['l2_avg_m']:7.3f} | "
                + " ".join(f"{x:7.3f}" for x in cols)
                + f" {m['collision_avg_pct']:7.3f}"
            )
        report["datasets"][dname] = ds_rep
        print()

    out = args.out
    if out is None:
        if len(datasets) == 1:
            out = args.pred_root / datasets[0] / "benchmark_l2_collision_1to5s.json"
        else:
            out = args.pred_root / "benchmark_l2_collision_1to5s_all.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"[wrote] {out}")


if __name__ == "__main__":
    main()
