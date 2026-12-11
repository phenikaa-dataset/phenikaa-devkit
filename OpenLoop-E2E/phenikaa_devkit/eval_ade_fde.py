#!/usr/bin/env python3
"""Open-loop ADE / FDE vs GT trajectories.

Predictions are ego-frame XY. GT future poses are transformed into the same
frame at t0.

GT sources (--gt-source):
  slam  : ego_pose/*.json (LiDAR SLAM) — default / previous behavior
  nav   : others/NAV_GPCHCX.csv (GNSS/INS lat/lon/heading → local ego XY)
  can   : others/VEHICLE_INFO.csv (speed + yaw_rate dead-reckoning)

Examples:
  python -m phenikaa_devkit.eval_ade_fde \\
    --pred-name predictions_sparsedrive.json --gt-source nav --horizons 1,2,3,4,5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from phenikaa_devkit.dataset import PhenikaaDataset, PhenikaaSequence, ts_to_us

DEFAULT_HORIZONS_S = (1.0, 2.0, 3.0, 5.0)
_WGS84_A = 6378137.0  # meters


def map_pred_axis(pred_xy: np.ndarray, axis: str) -> np.ndarray:
    """Map model ego XY into Phenikaa ego frame (x-forward, y-left/right)."""
    p = np.asarray(pred_xy, dtype=np.float64)
    if axis in ("xy", "none", "identity"):
        return p
    if axis == "yx":
        return p[:, ::-1].copy()
    if axis == "y_-x":
        # SparseDrive/DiffusionDrive planning often uses +Y forward, +X left.
        return np.stack([p[:, 1], -p[:, 0]], axis=1)
    if axis == "-y_x":
        return np.stack([-p[:, 1], p[:, 0]], axis=1)
    raise ValueError(f"Unknown --pred-axis {axis}")


def _yaw(R: np.ndarray) -> float:
    return float(math.atan2(R[1, 0], R[0, 0]))


def _lerp_rows(ts_us: np.ndarray, rows: np.ndarray, target_us: int) -> np.ndarray | None:
    """Linear interpolate row vectors at target_us. rows: (N, D)."""
    if target_us < ts_us[0] or target_us > ts_us[-1]:
        return None
    j = int(np.searchsorted(ts_us, target_us, side="right") - 1)
    j = max(0, min(j, len(ts_us) - 2))
    dt = ts_us[j + 1] - ts_us[j]
    a = 0.0 if dt <= 0 else (target_us - ts_us[j]) / dt
    return (1.0 - a) * rows[j] + a * rows[j + 1]


@lru_cache(maxsize=256)
def _load_nav_gpchcx(seq_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (ts_us, enu_xy_m [N,2] east/north, heading_rad_from_north_cw [N])."""
    path = Path(seq_path) / "others" / "NAV_GPCHCX.csv"
    if not path.is_file():
        return None
    ts_list: list[int] = []
    lats: list[float] = []
    lons: list[float] = []
    heads: list[float] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts_list.append(ts_to_us(row["Timestamp"]))
                lats.append(float(row["Latitude"]))
                lons.append(float(row["Longitude"]))
                # Heading: deg clockwise from North (matches atan2(Ve, Vn)).
                heads.append(math.radians(float(row["Heading"])))
            except (KeyError, ValueError):
                continue
    if len(ts_list) < 2:
        return None
    ts = np.asarray(ts_list, dtype=np.int64)
    lat = np.deg2rad(np.asarray(lats, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lons, dtype=np.float64))
    lat0, lon0 = lat[0], lon[0]
    east = (lon - lon0) * math.cos(lat0) * _WGS84_A
    north = (lat - lat0) * _WGS84_A
    enu = np.stack([east, north], axis=1)
    heading = np.asarray(heads, dtype=np.float64)
    return ts, enu, heading


@lru_cache(maxsize=256)
def _load_can_vehicle_info(
    seq_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (ts_us, speed_mps [N], yaw_rate_rad_s [N]).

    VEHICLE_INFO.vehicle_speed is km/h; yaw_rate is deg/s (positive = ego CCW / left).
    """
    path = Path(seq_path) / "others" / "VEHICLE_INFO.csv"
    if not path.is_file():
        return None
    ts_list: list[int] = []
    spd: list[float] = []
    yawr: list[float] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts_list.append(ts_to_us(row["Timestamp"]))
                spd.append(float(row["vehicle_speed"]) / 3.6)
                yawr.append(math.radians(float(row["yaw_rate"])))
            except (KeyError, ValueError):
                continue
    if len(ts_list) < 2:
        return None
    return (
        np.asarray(ts_list, dtype=np.int64),
        np.asarray(spd, dtype=np.float64),
        np.asarray(yawr, dtype=np.float64),
    )


def _enu_to_ego_xy(d_east: float, d_north: float, heading_rad: float) -> np.ndarray:
    """ENU delta → ego (x-forward, y-left) given heading CW-from-North."""
    s, c = math.sin(heading_rad), math.cos(heading_rad)
    x = d_east * s + d_north * c
    y = -d_east * c + d_north * s
    return np.array([x, y], dtype=np.float64)


def gt_future_xy_slam(
    seq: PhenikaaSequence,
    frame_id: str,
    n_steps: int,
    dt_s: float = 0.1,
) -> np.ndarray | None:
    """Return (n_steps, 2) GT XY from ego_pose (SLAM) in ego frame at frame_id."""
    frames = seq.frame_ids("lidar")
    ego_ids = sorted((seq.path / "ego_pose").glob("*.json"), key=lambda p: ts_to_us(p.stem))
    ego_names = [p.stem for p in ego_ids]
    if frame_id not in ego_names and frame_id not in frames:
        return None

    t0 = seq.ego_pose(frame_id)
    t0_inv = np.linalg.inv(t0)
    t0_us = ts_to_us(frame_id)
    ego_ts = np.array([ts_to_us(n) for n in ego_names], dtype=np.int64)
    poses = [seq.ego_pose(n) for n in ego_names]

    out = np.zeros((n_steps, 2), dtype=np.float64)
    for k in range(n_steps):
        target_us = t0_us + int(round((k + 1) * dt_s * 1e6))
        if target_us > ego_ts[-1] or target_us < ego_ts[0]:
            return None
        j = int(np.searchsorted(ego_ts, target_us, side="right") - 1)
        j = max(0, min(j, len(ego_ts) - 2))
        a = (target_us - ego_ts[j]) / max(ego_ts[j + 1] - ego_ts[j], 1)
        Tj = poses[j]
        Tj1 = poses[j + 1]
        T = Tj.copy()
        T[:3, 3] = (1 - a) * Tj[:3, 3] + a * Tj1[:3, 3]
        if a > 0.5:
            T[:3, :3] = Tj1[:3, :3]
        rel = t0_inv @ T
        out[k] = rel[:2, 3]
    return out


def gt_future_xy_nav(
    seq: PhenikaaSequence,
    frame_id: str,
    n_steps: int,
    dt_s: float = 0.1,
) -> np.ndarray | None:
    """GT from NAV_GPCHCX lat/lon → local ego XY at t0."""
    loaded = _load_nav_gpchcx(str(seq.path))
    if loaded is None:
        return None
    ts, enu, heading = loaded
    t0_us = ts_to_us(frame_id)
    state0 = _lerp_rows(ts, np.concatenate([enu, heading[:, None]], axis=1), t0_us)
    if state0 is None:
        return None
    enu0 = state0[:2]
    h0 = float(state0[2])

    out = np.zeros((n_steps, 2), dtype=np.float64)
    for k in range(n_steps):
        target_us = t0_us + int(round((k + 1) * dt_s * 1e6))
        st = _lerp_rows(ts, enu, target_us)
        if st is None:
            return None
        out[k] = _enu_to_ego_xy(float(st[0] - enu0[0]), float(st[1] - enu0[1]), h0)
    return out


def gt_future_xy_can(
    seq: PhenikaaSequence,
    frame_id: str,
    n_steps: int,
    dt_s: float = 0.1,
) -> np.ndarray | None:
    """GT from CAN VEHICLE_INFO: integrate speed + yaw_rate in ego frame at t0."""
    loaded = _load_can_vehicle_info(str(seq.path))
    if loaded is None:
        return None
    ts, spd, yawr = loaded
    t0_us = ts_to_us(frame_id)
    t_end = t0_us + int(round(n_steps * dt_s * 1e6))
    if t0_us < ts[0] or t_end > ts[-1]:
        return None

    # Integrate along CAN timeline from t0, sample at prediction times.
    i0 = int(np.searchsorted(ts, t0_us, side="left"))
    i0 = max(0, min(i0, len(ts) - 2))
    # Start exactly at t0 by partial first step.
    x = y = yaw = 0.0
    samples: dict[int, np.ndarray] = {}
    targets = [
        t0_us + int(round((k + 1) * dt_s * 1e6)) for k in range(n_steps)
    ]
    ti = 0

    def _maybe_record(t_cur: int, x_: float, y_: float) -> None:
        nonlocal ti
        while ti < len(targets) and t_cur >= targets[ti]:
            samples[ti] = np.array([x_, y_], dtype=np.float64)
            ti += 1

    # advance from t0: if ts[i0] > t0, back up one for interpolation start
    if ts[i0] > t0_us and i0 > 0:
        i0 -= 1
    t_cur = t0_us
    # seed speed/yaw at t0
    st0 = _lerp_rows(ts, np.stack([spd, yawr], axis=1), t0_us)
    if st0 is None:
        return None
    v_prev, w_prev = float(st0[0]), float(st0[1])

    for i in range(i0, len(ts) - 1):
        t_next = int(ts[i + 1])
        if t_next <= t0_us:
            v_prev, w_prev = float(spd[i + 1]), float(yawr[i + 1])
            t_cur = t_next
            continue
        # segment from max(t_cur, t0) to t_next, but we already set t_cur>=t0
        dt = (t_next - t_cur) / 1e6
        if dt <= 0 or dt > 0.5:
            t_cur = t_next
            v_prev, w_prev = float(spd[i + 1]), float(yawr[i + 1])
            continue
        v = 0.5 * (v_prev + float(spd[i + 1]))
        w = 0.5 * (w_prev + float(yawr[i + 1]))
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w * dt
        t_cur = t_next
        v_prev, w_prev = float(spd[i + 1]), float(yawr[i + 1])
        _maybe_record(t_cur, x, y)
        if ti >= n_steps:
            break

    if len(samples) < n_steps:
        return None
    return np.stack([samples[k] for k in range(n_steps)], axis=0)


def gt_future_xy_ego(
    seq: PhenikaaSequence,
    frame_id: str,
    n_steps: int,
    dt_s: float = 0.1,
    source: str = "slam",
) -> np.ndarray | None:
    src = source.lower()
    if src in ("slam", "ego_pose", "pose"):
        return gt_future_xy_slam(seq, frame_id, n_steps, dt_s=dt_s)
    if src in ("nav", "nav_gpchcx", "gps", "gnss"):
        return gt_future_xy_nav(seq, frame_id, n_steps, dt_s=dt_s)
    if src in ("can", "vehicle_info", "vehicle"):
        return gt_future_xy_can(seq, frame_id, n_steps, dt_s=dt_s)
    raise ValueError(f"Unknown GT source: {source}")


def extend_pred_const_vel(pred_xy: np.ndarray, n_steps: int) -> np.ndarray:
    """Pad / extend pred to n_steps with constant last-step velocity."""
    p = np.asarray(pred_xy, dtype=np.float64)
    if len(p) >= n_steps:
        return p[:n_steps]
    if len(p) == 0:
        return np.zeros((n_steps, 2), dtype=np.float64)
    if len(p) == 1:
        v = p[0]
    else:
        v = p[-1] - p[-2]
    out = np.zeros((n_steps, 2), dtype=np.float64)
    out[: len(p)] = p
    for k in range(len(p), n_steps):
        out[k] = out[k - 1] + v
    return out


def resample_traj_time(
    pred_xy: np.ndarray,
    *,
    dt_src: float,
    dt_dst: float,
    n_steps: int,
) -> np.ndarray:
    """Resample waypoints onto a uniform time grid.

    ``pred_xy[i]`` is the pose at time ``(i+1)*dt_src`` (rear-axle / ego frame).
    Returns ``(n_steps, 2)`` at ``(k+1)*dt_dst``. Beyond the last source sample,
    extends with constant last-step velocity (not clamp).
    """
    p = np.asarray(pred_xy, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] == 0:
        return np.zeros((n_steps, 2), dtype=np.float64)
    t_src = (np.arange(1, len(p) + 1, dtype=np.float64)) * float(dt_src)
    t_dst = (np.arange(1, n_steps + 1, dtype=np.float64)) * float(dt_dst)
    out = np.zeros((n_steps, 2), dtype=np.float64)
    for j in range(2):
        out[:, j] = np.interp(t_dst, t_src, p[:, j])
    t_last = float(t_src[-1])
    if len(p) >= 2:
        v = (p[-1] - p[-2]) / float(dt_src)
    else:
        v = p[-1] / float(dt_src)
    for i, t in enumerate(t_dst):
        if t > t_last + 1e-9:
            out[i] = p[-1] + v * (t - t_last)
    return out


def ade_fde(
    pred_xy: np.ndarray,
    gt_xy: np.ndarray,
    horizons_s: tuple[float, ...],
    dt_s: float = 0.1,
):
    """pred/gt: (T, 2). Returns dict horizon -> {ade, fde}."""
    metrics = {}
    for h in horizons_s:
        n = int(round(h / dt_s))
        if n <= 0 or n > len(pred_xy) or n > len(gt_xy):
            continue
        err = np.linalg.norm(pred_xy[:n] - gt_xy[:n], axis=1)
        metrics[f"{h:g}s"] = {
            "ade_m": float(err.mean()),
            "fde_m": float(err[-1]),
            "n_steps": n,
        }
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pred-root",
        type=Path,
        default=Path("/media/z/SSD_4T_11/11_11_2026_All_Sequences_autoe2e_out"),
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/media/z/SSD_4T_11/11_11_2026_All_Sequences"),
    )
    ap.add_argument("--dataset", default=None)
    ap.add_argument(
        "--pred-name",
        default="predictions_diffusiondrive.json",
        help="predictions json filename inside each sequence folder",
    )
    ap.add_argument(
        "--horizons",
        default="1,2,3,4,5",
        help="seconds, comma-separated",
    )
    ap.add_argument("--dt", type=float, default=0.5, help="pred timestep seconds")
    ap.add_argument(
        "--pred-axis",
        default="y_-x",
        help="map pred coords to Phenikaa x-forward: xy|yx|y_-x|-y_x",
    )
    ap.add_argument(
        "--extend-pred",
        action="store_true",
        default=True,
        help="extend short preds with const-vel to cover long horizons (default on)",
    )
    ap.add_argument(
        "--no-extend-pred",
        action="store_false",
        dest="extend_pred",
    )
    ap.add_argument(
        "--gt-source",
        default="slam",
        choices=("slam", "nav", "can"),
        help="GT trajectory: slam=ego_pose, nav=NAV_GPCHCX, can=VEHICLE_INFO",
    )
    ap.add_argument("--out", type=Path, default=None, help="metrics json path")
    ap.add_argument(
        "--flat-seq",
        action="store_true",
        default=True,
        help="Preds stored as <pred-root>/<seq_id>/ (no DATASET_ folder)",
    )
    ap.add_argument("--no-flat-seq", action="store_false", dest="flat_seq")
    ap.add_argument(
        "--seq-index",
        type=Path,
        default=None,
        help="JSON map {seq_id: dataset} for flat layout (default: <pred-root>/seq_index.json)",
    )
    args = ap.parse_args()

    horizons = tuple(float(x) for x in args.horizons.split(","))
    dt_s = float(args.dt)
    max_h = max(horizons)
    n_need = int(round(max_h / dt_s))
    gt_source = args.gt_source

    from phenikaa_devkit.pred_io import iter_pred_sequences, load_seq_index

    ds = PhenikaaDataset(args.data_root)
    seq_index_path = args.seq_index
    if seq_index_path is None:
        cand = Path(args.pred_root) / "seq_index.json"
        if cand.is_file():
            seq_index_path = cand
        else:
            # common: preds/<method>/ + index at benchmark out/anchor/
            parent = Path(args.pred_root).parent
            for alt in (
                parent / "seq_index.json",
                parent / "anchor" / "seq_index.json",
                parent.parent / "seq_index.json",
                parent.parent / "anchor" / "seq_index.json",
            ):
                if alt.is_file():
                    seq_index_path = alt
                    break
    seq_index = load_seq_index(seq_index_path)

    per_sample = []
    sums = {f"{h:g}s": {"ade": [], "fde": []} for h in horizons}

    seq_list = iter_pred_sequences(
        args.pred_root,
        flat_seq=bool(args.flat_seq),
        seq_index=seq_index,
        dataset=args.dataset,
    )
    if not seq_list and args.flat_seq:
        # auto-fallback to legacy DATASET_/seq if flat finds nothing
        seq_list = iter_pred_sequences(
            args.pred_root, flat_seq=False, dataset=args.dataset
        )

    for dname, seq_id, seq_dir in seq_list:
        pred_path = seq_dir / args.pred_name
        if not pred_path.is_file():
            alt = seq_dir / "predictions.json"
            pred_path = alt if alt.is_file() else pred_path
        if not pred_path.is_file():
            continue
        preds = json.loads(pred_path.read_text())
        seq = PhenikaaSequence(args.data_root, dname, seq_id)
        for pred in preds:
            fid = pred["frame_id"]
            pred_xy = map_pred_axis(pred["trajectory_xy_m"], args.pred_axis)
            gt = gt_future_xy_ego(seq, fid, n_need, dt_s=dt_s, source=gt_source)
            if gt is None:
                continue
            if len(pred_xy) < n_need:
                if not args.extend_pred:
                    continue
                pred_xy = extend_pred_const_vel(pred_xy, n_need)
            m = ade_fde(pred_xy, gt, horizons, dt_s=dt_s)
            row = {
                "dataset": dname,
                "sequence": seq_id,
                "frame_id": fid,
                "mode": pred.get("mode"),
                "model": pred.get("model"),
                "gt_source": gt_source,
                "metrics": m,
            }
            per_sample.append(row)
            for hk, v in m.items():
                sums[hk]["ade"].append(v["ade_m"])
                sums[hk]["fde"].append(v["fde_m"])

    gt_label = {
        "slam": "ego_pose(SLAM)",
        "nav": "NAV_GPCHCX",
        "can": "VEHICLE_INFO(CAN)",
    }[gt_source]
    summary = {
        "n_samples": len(per_sample),
        "horizons_s": list(horizons),
        "dt_s": dt_s,
        "pred_axis": args.pred_axis,
        "gt_source": gt_source,
        "protocol": (
            f"open-loop ADE/FDE vs {gt_label}, Phenikaa ego-frame at t0, "
            f"dt={dt_s}s, pred_axis={args.pred_axis}, "
            f"extend_pred_const_vel={bool(args.extend_pred)}"
        ),
        "aggregate": {},
    }
    for hk, vals in sums.items():
        if not vals["ade"]:
            continue
        summary["aggregate"][hk] = {
            "ADE_m": float(np.mean(vals["ade"])),
            "FDE_m": float(np.mean(vals["fde"])),
            "n": len(vals["ade"]),
        }
    if summary["aggregate"]:
        ades = [v["ADE_m"] for v in summary["aggregate"].values()]
        fdes = [v["FDE_m"] for v in summary["aggregate"].values()]
        summary["aggregate"]["Avg"] = {
            "ADE_m": float(np.mean(ades)),
            "FDE_m": float(np.mean(fdes)),
            "note": "mean over reported horizons",
        }

    tag = Path(args.pred_name).stem.replace("predictions_", "") or "default"
    out_path = args.out or (
        args.pred_root
        / (args.dataset or "ALL")
        / f"ade_fde_{tag}_{gt_source}_1to5s.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "per_sample": per_sample}
    out_path.write_text(json.dumps(payload, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"[wrote] {out_path}")


if __name__ == "__main__":
    main()
