#!/usr/bin/env python3
"""Parallel ADE / FDE / Collision for all benchmark methods.

Optimizations vs sequential eval_ade_fde + eval_planning_l2_collision:
  1. Share GT ego future + future object boxes across all methods
  2. Score ADE + Col_full + Col_front in one pass per sample
  3. ProcessPool over sequences (CPU)
  4. Fast OBB SAT collision (NumPy; optional batched torch CUDA)

Example:
  python -m phenikaa_devkit.eval_all_parallel \\
    --out outputs/benchmark_test_p2f5_2hz_flat \\
    --workers 24 --device cpu

  python -m phenikaa_devkit.eval_all_parallel \\
    --out outputs/benchmark_test_p2f5_2hz_flat \\
    --methods sparsedrive_ft,diffusiondrive_base --workers 16 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DEFAULT = Path("/media/server-03/8TB_03/11_11_2026_All_Sequences")

# method_id -> (pred_json_name, pred_axis)
METHODS: dict[str, tuple[str, str]] = {
    "sparsedrive_base": ("predictions_sparsedrive_base.json", "y_-x"),
    "sparsedrive_ft": ("predictions_sparsedrive_ft.json", "xy"),
    "diffusiondrive_base": ("predictions_diffusiondrive.json", "y_-x"),
    "diffusiondrive_ft": ("predictions_diffusiondrive.json", "y_-x"),
    "fpd_base": ("predictions_fpd_drive.json", "xy"),
    "fpd_ft": ("predictions_fpd_drive.json", "xy"),
    "drivor_base": ("predictions_drivor.json", "xy"),
    "drivor_ft": ("predictions_drivor.json", "xy"),
    "prix_base": ("predictions_prix.json", "xy"),
    "prix_ft": ("predictions_prix.json", "xy"),
    "prix_r50_ft": ("predictions_prix.json", "xy"),
    "vad_tiny_base": ("predictions_vad_tiny.json", "y_-x"),
    # FT trained on Phenikaa x-forward deltas → already xy (do NOT apply y_-x)
    "vad_tiny_ft": ("predictions_vad_tiny_ft.json", "xy"),
}

HORIZONS = (1.0, 2.0, 3.0, 4.0, 5.0)
DT = 0.5

# Ego footprint (same as eval_planning_l2_collision)
EGO_REAR_OVERHANG = 0.946
EGO_FRONT_OVERHANG = 0.854
EGO_WHEEL_BASE = 2.95
EGO_L = EGO_REAR_OVERHANG + EGO_WHEEL_BASE + EGO_FRONT_OVERHANG  # 4.750
EGO_W = 1.934
EGO_REAR_AXLE_TO_CENTER = 0.5 * EGO_L - EGO_REAR_OVERHANG  # 1.429


# ---------------------------------------------------------------------------
# Fast 2D OBB collision (SAT) — avoids shapely per-pair overhead
# ---------------------------------------------------------------------------


def _obb_corners(cx: float, cy: float, length: float, width: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array(
        [[-hl, -hw], [-hl, hw], [hl, hw], [hl, -hw]], dtype=np.float64
    )
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ R.T + np.array([cx, cy], dtype=np.float64)


def _sat_overlap(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    """True if two convex quads overlap (SAT)."""
    for poly in (poly_a, poly_b):
        for i in range(4):
            p0, p1 = poly[i], poly[(i + 1) % 4]
            axis = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]], dtype=np.float64)
            n = float(np.linalg.norm(axis))
            if n < 1e-12:
                continue
            axis /= n
            pa = poly_a @ axis
            pb = poly_b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def _boxes_to_corners(boxes: np.ndarray) -> np.ndarray:
    """boxes (N,7) -> (N,4,2) BEV corners. Same convention as eval_planning_l2_collision."""
    if boxes.size == 0:
        return np.zeros((0, 4, 2), dtype=np.float64)
    # Match SparseDrive box3d_to_corners: dims [l,w] with xy around center
    n = boxes.shape[0]
    dims = boxes[:, 3:5].astype(np.float64)
    c = np.cos(boxes[:, 6])
    s = np.sin(boxes[:, 6])
    hl = 0.5 * dims[:, 0]
    hw = 0.5 * dims[:, 1]
    # (N,4,2) local corners
    locs = np.empty((n, 4, 2), dtype=np.float64)
    locs[:, 0, 0] = -hl
    locs[:, 0, 1] = -hw
    locs[:, 1, 0] = -hl
    locs[:, 1, 1] = hw
    locs[:, 2, 0] = hl
    locs[:, 2, 1] = hw
    locs[:, 3, 0] = hl
    locs[:, 3, 1] = -hw
    # rotate: [x'; c*x - s*y, y'= s*x + c*y]
    x = locs[..., 0]
    y = locs[..., 1]
    xr = c[:, None] * x - s[:, None] * y
    yr = s[:, None] * x + c[:, None] * y
    out = np.stack([xr, yr], axis=-1)
    out[..., 0] += boxes[:, 0:1].reshape(n, 1)
    out[..., 1] += boxes[:, 1:2].reshape(n, 1)
    return out


def check_collision_fast(
    ego_xy: np.ndarray,
    yaw: float,
    boxes: np.ndarray,
    *,
    mode: str = "hood_front",
) -> bool:
    if boxes.shape[0] == 0:
        return False
    xy = np.asarray(ego_xy, dtype=np.float64)[:2]
    obj_corners = _boxes_to_corners(boxes)

    if mode == "full":
        cx = xy[0] + EGO_REAR_AXLE_TO_CENTER * math.cos(yaw)
        cy = xy[1] + EGO_REAR_AXLE_TO_CENTER * math.sin(yaw)
        ego_poly = _obb_corners(cx, cy, EGO_L, EGO_W, yaw)
        for corners in obj_corners:
            if _sat_overlap(ego_poly, corners):
                return True
        return False

    # hood_front: same polygon as _hood_polygon (wheel_base → bumper)
    c, s = math.cos(yaw), math.sin(yaw)
    half_w = 0.5 * EGO_W
    x0, x1 = EGO_WHEEL_BASE, EGO_WHEEL_BASE + EGO_FRONT_OVERHANG
    local = np.array(
        [[x0, -half_w], [x0, half_w], [x1, half_w], [x1, -half_w]],
        dtype=np.float64,
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    hood_poly = local @ rot.T + xy
    half_w_corr = 0.5 * EGO_W + 0.15
    for b, corners in zip(boxes, obj_corners):
        if not _sat_overlap(hood_poly, corners):
            continue
        dx, dy = float(b[0]) - xy[0], float(b[1]) - xy[1]
        xb = c * dx + s * dy
        yb = -s * dx + c * dy
        if xb >= EGO_WHEEL_BASE and abs(yb) <= half_w_corr:
            return True
    return False


def get_yaw(traj: np.ndarray) -> np.ndarray:
    start, end = traj[0], traj[-1]
    if float(np.linalg.norm(end - start)) < 0.5:
        return np.zeros((traj.shape[0],), dtype=np.float64)
    zeros = np.zeros((1, 2), dtype=np.float64)
    cat = np.concatenate([zeros, traj], axis=0)
    yaw = np.zeros(traj.shape[0] + 1, dtype=np.float64)
    yaw[1:-1] = np.arctan2(cat[2:, 1] - cat[:-2, 1], cat[2:, 0] - cat[:-2, 0])
    yaw[-1] = math.atan2(cat[-1, 1] - cat[-2, 1], cat[-1, 0] - cat[-2, 0])
    return yaw[1:]


# ---------------------------------------------------------------------------
# Optional CUDA batched OBB (full-mode only for speed; falls back otherwise)
# ---------------------------------------------------------------------------


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Worker: one sequence, all methods
# ---------------------------------------------------------------------------


@dataclass
class SeqJob:
    dataset: str
    seq_id: str
    methods: list[str]  # method ids present under preds/


def _load_preds(seq_dir: Path, pred_name: str) -> list[dict]:
    path = seq_dir / pred_name
    if not path.is_file():
        return []
    return json.loads(path.read_text())


def _score_sequence(job: SeqJob, cfg: dict) -> dict[str, Any]:
    """Score one sequence for all requested methods. Returns per-method accumulators."""
    from phenikaa_devkit.dataset import PhenikaaSequence
    from phenikaa_devkit.eval_ade_fde import (
        ade_fde,
        extend_pred_const_vel,
        gt_future_xy_ego,
        map_pred_axis,
    )
    from phenikaa_devkit.eval_planning_l2_collision import future_boxes_in_t0

    data_root = Path(cfg["data_root"])
    preds_root = Path(cfg["preds_root"])
    n_steps = int(cfg["n_steps"])
    horizons = tuple(cfg["horizons"])
    dt = float(cfg["dt"])
    use_fast = bool(cfg.get("fast_collision", True))

    coll_fn = check_collision_fast if use_fast else None
    if coll_fn is None:
        from phenikaa_devkit.eval_planning_l2_collision import check_collision as coll_fn

    seq = PhenikaaSequence(data_root, job.dataset, job.seq_id)

    # method -> list of preds
    method_preds: dict[str, dict[str, np.ndarray]] = {}
    for mid in job.methods:
        pred_name, axis = METHODS[mid]
        seq_dir = preds_root / mid / job.seq_id
        raw = _load_preds(seq_dir, pred_name)
        by_fid: dict[str, np.ndarray] = {}
        for p in raw:
            fid = str(p["frame_id"])
            xy = map_pred_axis(p["trajectory_xy_m"], axis)
            if len(xy) < n_steps:
                xy = extend_pred_const_vel(xy, n_steps)
            by_fid[fid] = np.asarray(xy, dtype=np.float64)
        method_preds[mid] = by_fid

    # union of frame ids
    fids: set[str] = set()
    for mp in method_preds.values():
        fids |= set(mp.keys())

    # accumulators
    acc: dict[str, Any] = {}
    for mid in job.methods:
        acc[mid] = {
            "ade": {f"{h:g}s": [] for h in horizons},
            "fde": {f"{h:g}s": [] for h in horizons},
            "l2_step": np.zeros((n_steps,), dtype=np.float64),
            "col_full_step": np.zeros((n_steps,), dtype=np.float64),
            "col_front_step": np.zeros((n_steps,), dtype=np.float64),
            "n_ade": 0,
            "n_col": 0,
        }

    for fid in sorted(fids):
        gt = gt_future_xy_ego(seq, fid, n_steps, dt_s=dt, source="slam")
        if gt is None:
            continue
        fut_boxes = future_boxes_in_t0(seq, fid, n_steps, dt)
        if fut_boxes is None:
            fut_boxes = [np.zeros((0, 7), dtype=np.float64) for _ in range(n_steps)]

        for mid in job.methods:
            pred = method_preds[mid].get(fid)
            if pred is None:
                continue
            # ADE/FDE
            m = ade_fde(pred, gt, horizons, dt_s=dt)
            a = acc[mid]
            for hk, v in m.items():
                a["ade"][hk].append(v["ade_m"])
                a["fde"][hk].append(v["fde_m"])
            a["n_ade"] += 1

            # per-step L2 + collision (shared boxes)
            T = min(n_steps, pred.shape[0], len(fut_boxes))
            yaw = get_yaw(pred[:T])
            for t in range(T):
                err = float(np.linalg.norm(pred[t] - gt[t]))
                a["l2_step"][t] += err
                boxes = fut_boxes[t]
                if check_collision_fast(pred[t], float(yaw[t]), boxes, mode="full"):
                    a["col_full_step"][t] += 1.0
                if check_collision_fast(pred[t], float(yaw[t]), boxes, mode="hood_front"):
                    a["col_front_step"][t] += 1.0
            a["n_col"] += 1

    # pack lists → sums for reduction
    out = {}
    for mid, a in acc.items():
        out[mid] = {
            "ade_sum": {h: float(np.sum(a["ade"][h])) for h in a["ade"]},
            "fde_sum": {h: float(np.sum(a["fde"][h])) for h in a["fde"]},
            "ade_n": {h: len(a["ade"][h]) for h in a["ade"]},
            "l2_step": a["l2_step"].tolist(),
            "col_full_step": a["col_full_step"].tolist(),
            "col_front_step": a["col_front_step"].tolist(),
            "n_ade": a["n_ade"],
            "n_col": a["n_col"],
        }
    return out


def _worker(args: tuple[SeqJob, dict]) -> dict[str, Any]:
    job, cfg = args
    try:
        return {"ok": True, "dataset": job.dataset, "seq_id": job.seq_id, "acc": _score_sequence(job, cfg)}
    except Exception as exc:
        return {
            "ok": False,
            "dataset": job.dataset,
            "seq_id": job.seq_id,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _discover_methods(preds_root: Path, want: list[str] | None) -> list[str]:
    found = []
    for mid in METHODS:
        if want and mid not in want:
            continue
        p = preds_root / mid
        if not p.is_dir():
            continue
        n = sum(
            1
            for d in p.iterdir()
            if d.is_dir() and d.name != "ALL" and any(d.glob("*_traj_xy_*.npy"))
        )
        if n > 0:
            found.append(mid)
            print(f"[discover] {mid}: {n} sequences with npy", flush=True)
    return found


def _build_jobs(
    preds_root: Path,
    seq_index: dict[str, str],
    methods: list[str],
    min_seq_complete: int,
) -> list[SeqJob]:
    # sequences = union across methods (score whatever is ready)
    seq_methods: dict[str, list[str]] = {}
    for mid in methods:
        root = preds_root / mid
        for d in root.iterdir():
            if not d.is_dir() or d.name == "ALL":
                continue
            if not any(d.glob("*_traj_xy_*.npy")):
                continue
            seq_methods.setdefault(d.name, []).append(mid)

    jobs = []
    for seq_id, mids in sorted(seq_methods.items()):
        ds = seq_index.get(seq_id)
        if ds is None:
            side = preds_root / mids[0] / seq_id / "dataset.txt"
            if side.is_file():
                ds = side.read_text().strip()
        if not ds:
            continue
        jobs.append(SeqJob(dataset=ds, seq_id=seq_id, methods=mids))
    print(
        f"[jobs] {len(jobs)} sequences, methods={methods} "
        f"(min_complete hint={min_seq_complete})",
        flush=True,
    )
    return jobs


def _reduce(accs: list[dict[str, Any]], methods: list[str], horizons: tuple[float, ...], n_steps: int) -> dict:
    empty = {
        mid: {
            "ade_sum": {f"{h:g}s": 0.0 for h in horizons},
            "fde_sum": {f"{h:g}s": 0.0 for h in horizons},
            "ade_n": {f"{h:g}s": 0 for h in horizons},
            "l2_step": np.zeros(n_steps),
            "col_full_step": np.zeros(n_steps),
            "col_front_step": np.zeros(n_steps),
            "n_ade": 0,
            "n_col": 0,
        }
        for mid in methods
    }
    for payload in accs:
        if not payload.get("ok"):
            continue
        for mid, a in payload["acc"].items():
            e = empty[mid]
            for h in e["ade_sum"]:
                e["ade_sum"][h] += a["ade_sum"].get(h, 0.0)
                e["fde_sum"][h] += a["fde_sum"].get(h, 0.0)
                e["ade_n"][h] += a["ade_n"].get(h, 0)
            e["l2_step"] += np.asarray(a["l2_step"], dtype=np.float64)
            e["col_full_step"] += np.asarray(a["col_full_step"], dtype=np.float64)
            e["col_front_step"] += np.asarray(a["col_front_step"], dtype=np.float64)
            e["n_ade"] += a["n_ade"]
            e["n_col"] += a["n_col"]

    results = {}
    for mid, e in empty.items():
        n_ade = max(1, e["n_ade"])
        n_col = max(1, e["n_col"])
        agg = {}
        for h in [f"{x:g}s" for x in horizons]:
            n = e["ade_n"][h]
            if n <= 0:
                continue
            agg[h] = {
                "ADE_m": e["ade_sum"][h] / n,
                "FDE_m": e["fde_sum"][h] / n,
                "n": n,
            }
        if agg:
            agg["Avg"] = {
                "ADE_m": float(np.mean([agg[h]["ADE_m"] for h in agg])),
                "FDE_m": float(np.mean([agg[h]["FDE_m"] for h in agg])),
            }

        def horizon_means(per_step: np.ndarray) -> dict[str, float]:
            out = {}
            for h in horizons:
                n = int(round(h / DT))
                out[f"{h:g}s"] = float(np.mean(per_step[:n]))
            out["Avg"] = float(np.mean(list(out.values())))
            return out

        l2 = e["l2_step"] / n_col
        cf = 100.0 * e["col_full_step"] / n_col
        ch = 100.0 * e["col_front_step"] / n_col
        results[mid] = {
            "n_ade": e["n_ade"],
            "n_col": e["n_col"],
            "ade_fde": agg,
            "l2_m": horizon_means(l2),
            "col_full_pct": horizon_means(cf),
            "col_front_pct": horizon_means(ch),
        }
    return results


def _write_outputs(out: Path, results: dict, elapsed_s: float) -> Path:
    scores = out / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for mid, r in results.items():
        mid_dir = scores / mid
        mid_dir.mkdir(parents=True, exist_ok=True)
        ade_payload = {
            "summary": {
                "n_samples": r["n_ade"],
                "horizons_s": list(HORIZONS),
                "dt_s": DT,
                "pred_axis": METHODS[mid][1],
                "gt_source": "slam",
                "protocol": "parallel ADE/FDE (shared GT)",
                "aggregate": r["ade_fde"],
            },
            "per_sample": [],
        }
        (mid_dir / "ade_fde.json").write_text(json.dumps(ade_payload, indent=2))
        # compact collision summary (compatible-ish)
        for mode, key in (("full", "col_full_pct"), ("hood_front", "col_front_pct")):
            name = (
                "l2_collision_fullbox_1934.json"
                if mode == "full"
                else "l2_collision_front_1934.json"
            )
            payload = {
                "protocol": "parallel L2/Col (shared GT boxes, SAT)",
                "collision_mode": mode,
                "gt_source": "slam",
                "dt_s": DT,
                "horizons_s": list(HORIZONS),
                "n_eval": r["n_col"],
                "l2_m": r["l2_m"],
                "collision_pct": r[key],
            }
            (mid_dir / name).write_text(json.dumps(payload, indent=2))
        (mid_dir / "PARALLEL_SCORED.json").write_text(
            json.dumps({"method": mid, "n_ade": r["n_ade"], "n_col": r["n_col"]}, indent=2)
            + "\n"
        )
        ade_avg = r["ade_fde"].get("Avg", {})
        summary_rows.append(
            {
                "method": mid,
                "n": r["n_ade"],
                "ADE_avg": ade_avg.get("ADE_m"),
                "FDE_avg": ade_avg.get("FDE_m"),
                "ColF_avg": r["col_full_pct"].get("Avg"),
                "ColH_avg": r["col_front_pct"].get("Avg"),
                "ADE": {h: r["ade_fde"][h]["ADE_m"] for h in r["ade_fde"] if h != "Avg"},
                "FDE": {h: r["ade_fde"][h]["FDE_m"] for h in r["ade_fde"] if h != "Avg"},
                "ColF": {h: r["col_full_pct"][h] for h in r["col_full_pct"] if h != "Avg"},
                "ColH": {h: r["col_front_pct"][h] for h in r["col_front_pct"] if h != "Avg"},
            }
        )

    table_md = ["# Parallel benchmark scores", "", f"elapsed_s={elapsed_s:.1f}", ""]
    table_md.append(
        "| method | n | ADE@1 | @2 | @3 | @4 | @5 | ADE_avg | FDE_avg | ColF_avg | ColH_avg |"
    )
    table_md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        ade = row["ADE"]
        table_md.append(
            f"| {row['method']} | {row['n']} | "
            f"{ade.get('1s', float('nan')):.3f} | {ade.get('2s', float('nan')):.3f} | "
            f"{ade.get('3s', float('nan')):.3f} | {ade.get('4s', float('nan')):.3f} | "
            f"{ade.get('5s', float('nan')):.3f} | "
            f"{row['ADE_avg']:.3f} | {row['FDE_avg']:.3f} | "
            f"{row['ColF_avg']:.2f} | {row['ColH_avg']:.2f} |"
        )
    md_path = out / "summary_table_parallel.md"
    md_path.write_text("\n".join(table_md) + "\n")
    (out / "summary_table_parallel.json").write_text(
        json.dumps({"elapsed_s": elapsed_s, "rows": summary_rows}, indent=2)
    )
    print(md_path.read_text())
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "benchmark_test_p2f5_2hz_flat",
    )
    ap.add_argument("--data-root", type=Path, default=DATA_DEFAULT)
    ap.add_argument(
        "--methods",
        default="all",
        help="comma list or 'all' (only methods with preds are scored)",
    )
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    ap.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="cuda reserved for future batched OBB; CPU ProcessPool is main path",
    )
    ap.add_argument("--min-seq", type=int, default=0, help="optional filter hint only")
    ap.add_argument("--fast-collision", action="store_true", default=True)
    ap.add_argument("--shapely-collision", action="store_false", dest="fast_collision")
    args = ap.parse_args()

    out = args.out.resolve()
    preds_root = out / "preds"
    seq_index_path = out / "seq_index.json"
    seq_index = {}
    if seq_index_path.is_file():
        seq_index = {str(k): str(v) for k, v in json.loads(seq_index_path.read_text()).items()}

    want = None if args.methods.strip() == "all" else [m.strip() for m in args.methods.split(",") if m.strip()]
    methods = _discover_methods(preds_root, want)
    if not methods:
        raise SystemExit("no methods with predictions found")

    if args.device == "cuda" and not _cuda_available():
        print("[warn] cuda requested but unavailable — using CPU workers", flush=True)

    jobs = _build_jobs(preds_root, seq_index, methods, args.min_seq)
    if not jobs:
        raise SystemExit("no sequence jobs")

    n_steps = int(round(max(HORIZONS) / DT))
    cfg = {
        "data_root": str(args.data_root),
        "preds_root": str(preds_root),
        "n_steps": n_steps,
        "horizons": list(HORIZONS),
        "dt": DT,
        "fast_collision": bool(args.fast_collision),
        "device": args.device,
    }

    t0 = time.perf_counter()
    workers = max(1, int(args.workers))
    print(f"[run] workers={workers} device={args.device} methods={methods}", flush=True)

    payloads: list[dict] = []
    if workers == 1:
        for j in jobs:
            payloads.append(_worker((j, cfg)))
            if len(payloads) % 50 == 0:
                print(f"[progress] {len(payloads)}/{len(jobs)}", flush=True)
    else:
        # spawn with limited in-flight
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker, (j, cfg)) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                payloads.append(fut.result())
                if i % 50 == 0 or i == len(futs):
                    n_err = sum(1 for p in payloads if not p.get("ok"))
                    print(f"[progress] {i}/{len(futs)} err={n_err}", flush=True)

    n_err = sum(1 for p in payloads if not p.get("ok"))
    if n_err:
        for p in payloads:
            if not p.get("ok"):
                print(f"[err] {p.get('dataset')}/{p.get('seq_id')}: {p.get('error')}", flush=True)
                break
        print(f"[warn] {n_err} sequences failed", flush=True)

    results = _reduce(payloads, methods, HORIZONS, n_steps)
    elapsed = time.perf_counter() - t0
    path = _write_outputs(out, results, elapsed)
    print(f"[done] {path} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    # Required for ProcessPool spawn safety on some platforms
    main()
