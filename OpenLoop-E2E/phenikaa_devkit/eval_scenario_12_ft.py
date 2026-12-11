#!/usr/bin/env python3
"""Evaluate 12 curated Phenikaa scenarios — FT methods only.

Scenarios mix Train / Val / Test. Script:
  1) writes a dedicated split
  2) infers missing FT preds (reuse Test preds when present)
  3) scores ADE / FDE / Collision
  4) saves tables under outputs/scenario_12_ft/

Example:
  conda activate OPC
  cd "/media/server-03/8TB_03/PHENIKAA DATASET"
  export PYTHONPATH="$PWD:$PYTHONPATH"
  python -m phenikaa_devkit.eval_scenario_12_ft
  python -m phenikaa_devkit.eval_scenario_12_ft --skip-infer   # score only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/media/server-03/8TB_03/11_11_2026_All_Sequences")
CALIB = ROOT / "Tutorials" / "Calib_Information"
TEST_PRED = ROOT / "outputs" / "benchmark_test_p2f5_2hz_flat" / "preds"
OUT_DEFAULT = ROOT / "outputs" / "scenario_12_ft"

# scenario_name, split_hint, dataset, seq_id
SCENARIOS: list[tuple[str, str, str, str]] = [
    ("COMPLEX CITY", "Train", "DATASET_20250923_111111_analyst", "1758620947-799749851"),
    ("COMPLEX URBAN", "Train", "DATASET_20251025_101150_analyst", "1761369270-299748898"),
    ("NIGHT TIME", "Train", "DATASET_20251024_150814_analyst", "1761305266-099746943"),
    ("NIGHT TIME ON BRIDGE", "Val", "DATASET_20251024_150814_analyst", "1761304062-999750853"),
    ("PARKING AREA", "Train", "DATASET_20251024_150814_analyst", "1761295680-499738932"),
    ("RAINY DAY", "Test", "DATASET_20251031_160426_analyst", "1761903872-999709368"),
    ("RAINY IN INTERSECTION", "Train", "DATASET_20251031_160426_analyst", "1761902609-699724436"),
    ("RESIDENTIAL AREA", "Test", "DATASET_20251024_150814_analyst", "1761297445-299745321"),
    ("ROUNDABOUT", "Train", "DATASET_20251024_150814_analyst", "1761297304-999733448"),
    ("RUSH HOUR", "Test", "DATASET_20250923_111111_analyst", "1758622371-299748421"),
    ("SUPER CROWDED", "Train", "DATASET_20251028_101218_analyst", "1761624166-199743986"),
    ("TWILIGHT ON BRIDGE", "Val", "DATASET_20251025_101150_analyst", "1761388819-399750710"),
]

FT_METHODS = [
    "sparsedrive_ft",
    "diffusiondrive_ft",
    "fpd_ft",
    "drivor_ft",
    "vad_tiny_ft",
]

LABELS = {
    "sparsedrive_ft": "SparseDrive FT",
    "diffusiondrive_ft": "DiffusionDrive FT",
    "fpd_ft": "FPD-Drive FT",
    "drivor_ft": "DrivoR FT",
    "vad_tiny_ft": "TinyVAD FT",
}

# pred json name + axis (must match eval_all_parallel)
METHOD_AXIS = {
    "sparsedrive_ft": ("predictions_sparsedrive_ft.json", "xy"),
    "diffusiondrive_ft": ("predictions_diffusiondrive.json", "y_-x"),
    "fpd_ft": ("predictions_fpd_drive.json", "xy"),
    "drivor_ft": ("predictions_drivor.json", "xy"),
    "vad_tiny_ft": ("predictions_vad_tiny_ft.json", "xy"),
}

HORIZONS = (1.0, 2.0, 3.0, 4.0, 5.0)
DT = 0.5


def _write_split(out: Path) -> Path:
    split = out / "scenario_12_split.txt"
    lines = [f"{ds}/{sid}" for _, _, ds, sid in SCENARIOS]
    split.write_text("\n".join(lines) + "\n")
    catalog = [
        {
            "scenario": name,
            "split": split_hint,
            "dataset": ds,
            "seq_id": sid,
        }
        for name, split_hint, ds, sid in SCENARIOS
    ]
    (out / "scenario_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    return split


def _symlink_or_copy_test_preds(out_preds: Path) -> None:
    """Reuse existing Test-set FT preds for the 3 Test sequences."""
    for _, split_hint, _, sid in SCENARIOS:
        if split_hint != "Test":
            continue
        for mid in FT_METHODS:
            src = TEST_PRED / mid / sid
            dst = out_preds / mid / sid
            if not src.is_dir():
                continue
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copytree(src, dst)


def _run_infer(out: Path, split: Path, batch_size: int) -> None:
    preds = out / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    _symlink_or_copy_test_preds(preds)

    # Build anchor + infer via eval_benchmark_test_all (skip score; we score ourselves)
    cmd = [
        sys.executable,
        "-m",
        "phenikaa_devkit.eval_benchmark_test_all",
        "--data-root",
        str(DATA_ROOT),
        "--calib",
        str(CALIB),
        "--split",
        str(split),
        "--out",
        str(out),
        "--stride",
        "5",
        "--min-frame-index",
        "20",
        "--max-frames",
        "27",
        "--batch-size",
        str(batch_size),
        "--methods",
        ",".join(FT_METHODS),
        "--skip-score",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    print("[infer]", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def _score(out: Path, workers: int) -> dict:
    """Score FT methods on the 12 sequences via eval_all_parallel helpers."""
    sys.path.insert(0, str(ROOT))
    from phenikaa_devkit.eval_all_parallel import (  # noqa: WPS433
        METHODS,
        HORIZONS as H,
        DT as D,
        SeqJob,
        _worker,
        _reduce,
        _write_outputs,
    )
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # Ensure METHODS includes our FT axes (already does)
    preds_root = out / "preds"
    seq_index = {sid: ds for _, _, ds, sid in SCENARIOS}
    (out / "seq_index.json").write_text(json.dumps(seq_index, indent=2) + "\n")

    want = [m for m in FT_METHODS if (preds_root / m).is_dir()]
    jobs: list[SeqJob] = []
    for _, _, ds, sid in SCENARIOS:
        mids = []
        for mid in want:
            d = preds_root / mid / sid
            if d.is_dir() and any(d.glob("*_traj_xy_*.npy")):
                mids.append(mid)
        if mids:
            jobs.append(SeqJob(dataset=ds, seq_id=sid, methods=mids))

    if not jobs:
        raise SystemExit("no sequences with predictions to score")

    n_steps = int(round(max(HORIZONS) / DT))
    cfg = {
        "data_root": str(DATA_ROOT),
        "preds_root": str(preds_root),
        "n_steps": n_steps,
        "horizons": list(HORIZONS),
        "dt": DT,
        "fast_collision": True,
        "device": "cpu",
    }

    # Restrict METHODS used by workers to FT only (and correct axes)
    # eval_all_parallel.METHODS already has correct axes for FT.
    t0 = time.perf_counter()
    payloads = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_worker, (j, cfg)) for j in jobs]
        for fut in as_completed(futs):
            payloads.append(fut.result())

    n_err = sum(1 for p in payloads if not p.get("ok"))
    if n_err:
        for p in payloads:
            if not p.get("ok"):
                print(f"[err] {p.get('dataset')}/{p.get('seq_id')}: {p.get('error')}", flush=True)
                break
        print(f"[warn] {n_err}/{len(payloads)} sequences failed", flush=True)

    results = _reduce(payloads, want, HORIZONS, n_steps)
    elapsed = time.perf_counter() - t0
    _write_outputs(out, results, elapsed)

    return {"aggregate": results, "elapsed_s": elapsed}


def _score_per_scenario(out: Path) -> list[dict]:
    import numpy as np
    from phenikaa_devkit.dataset import PhenikaaSequence
    from phenikaa_devkit.eval_ade_fde import (
        ade_fde,
        extend_pred_const_vel,
        gt_future_xy_ego,
        map_pred_axis,
    )
    from phenikaa_devkit.eval_all_parallel import check_collision_fast, get_yaw
    from phenikaa_devkit.eval_planning_l2_collision import future_boxes_in_t0

    preds_root = out / "preds"
    n_steps = 10
    rows = []
    for name, split_hint, ds, sid in SCENARIOS:
        seq = PhenikaaSequence(DATA_ROOT, ds, sid)
        scene_row: dict = {
            "scenario": name,
            "split": split_hint,
            "dataset": ds,
            "seq_id": sid,
            "methods": {},
        }
        for mid in FT_METHODS:
            pred_name, axis = METHOD_AXIS[mid]
            seq_dir = preds_root / mid / sid
            if not seq_dir.is_dir():
                continue
            ades = {h: [] for h in HORIZONS}
            fdes = {h: [] for h in HORIZONS}
            col_full = {h: [] for h in HORIZONS}
            n = 0
            for f in sorted(seq_dir.glob("*_traj_xy_*.npy")):
                fid = f.name.split("_traj_xy_")[0]
                gt = gt_future_xy_ego(seq, fid, n_steps, dt_s=DT, source="slam")
                if gt is None:
                    continue
                xy = np.load(f).astype(np.float64)
                xy = map_pred_axis(xy, axis)
                if len(xy) < n_steps:
                    xy = extend_pred_const_vel(xy, n_steps)
                m = ade_fde(xy, gt, HORIZONS, dt_s=DT)
                for h in HORIZONS:
                    hk = f"{h:g}s"
                    ades[h].append(m[hk]["ade_m"])
                    fdes[h].append(m[hk]["fde_m"])
                fut_boxes = future_boxes_in_t0(seq, fid, n_steps, DT)
                if fut_boxes is None:
                    fut_boxes = [np.zeros((0, 7)) for _ in range(n_steps)]
                yaw = get_yaw(xy[:n_steps])
                hit = [False] * n_steps
                for t in range(n_steps):
                    hit[t] = check_collision_fast(
                        xy[t], float(yaw[t]), fut_boxes[t], mode="full"
                    )
                for h in HORIZONS:
                    k = int(h / DT)
                    col_full[h].append(1.0 if any(hit[:k]) else 0.0)
                n += 1
            if n == 0:
                continue
            scene_row["methods"][mid] = {
                "n": n,
                "ADE": {f"{h:g}s": float(np.mean(ades[h])) for h in HORIZONS},
                "FDE": {f"{h:g}s": float(np.mean(fdes[h])) for h in HORIZONS},
                "ColF": {f"{h:g}s": 100.0 * float(np.mean(col_full[h])) for h in HORIZONS},
            }
        rows.append(scene_row)
    return rows


def _f(x, nd=3):
    return f"{float(x):.{nd}f}"


def _write_report(out: Path, per_scene: list[dict], aggregate: dict) -> Path:
    lines: list[str] = []
    lines.append("=" * 120)
    lines.append("Phenikaa — 12 curated scenarios | FT methods only")
    lines.append(f"out: {out}")
    lines.append("protocol: past2s / future5s @ 2Hz | GT=slam | Col=full-box (%)")
    lines.append(f"scenarios: {len(SCENARIOS)}  |  FT methods: {len(FT_METHODS)}")
    lines.append("=" * 120)
    lines.append("")

    # Aggregate table (same style as analyst)
    lines.append("## Aggregate (all 12 scenarios)")
    lines.append("")
    hdr = (
        f"{'Method':<24}"
        f"{'ADE (m)':^48}"
        f"{'FDE (m)':^48}"
        f"{'Collision (%)':^40}"
    )
    lines.append(hdr)
    sub = (
        f"{'':<24}"
        + "".join(f"{h:>8}" for h in ("1s", "2s", "3s", "4s", "5s"))
        + "".join(f"{h:>8}" for h in ("1s", "2s", "3s", "4s", "5s"))
        + "".join(f"{h:>8}" for h in ("1s", "2s", "3s", "4s", "5s"))
    )
    lines.append(sub)
    lines.append("-" * 120)

    by_id = {r["method"]: r for r in aggregate.get("rows", [])}
    for mid in FT_METHODS:
        r = by_id.get(mid)
        if not r:
            continue
        label = LABELS.get(mid, mid)
        ade = "".join(_f(r["ADE"][f"{h:g}s"]).rjust(8) for h in HORIZONS)
        fde = "".join(_f(r["FDE"][f"{h:g}s"]).rjust(8) for h in HORIZONS)
        col = "".join(_f(r["ColF"][f"{h:g}s"], 2).rjust(8) for h in HORIZONS)
        lines.append(f"{label:<24}{ade}{fde}{col}")
    lines.append("-" * 120)
    lines.append("")

    # Per-scenario @5s summary
    lines.append("## Per-scenario @5s (ADE | FDE | ColF%)")
    lines.append("")
    mlabels = [LABELS[m] for m in FT_METHODS]
    # header
    lines.append(
        f"{'Scenario':<24}{'split':<6}"
        + "".join(f"{lab:>22}" for lab in mlabels)
    )
    lines.append("-" * (30 + 22 * len(FT_METHODS)))
    for sc in per_scene:
        cells = []
        for mid in FT_METHODS:
            mm = sc["methods"].get(mid)
            if not mm:
                cells.append(f"{'—':>22}")
            else:
                a = mm["ADE"]["5s"]
                f = mm["FDE"]["5s"]
                c = mm["ColF"]["5s"]
                cells.append(f"{a:5.2f}/{f:5.2f}/{c:4.1f}".rjust(22))
        lines.append(
            f"{sc['scenario']:<24}{sc['split']:<6}" + "".join(cells)
        )
    lines.append("-" * (30 + 22 * len(FT_METHODS)))
    lines.append("Cell format: ADE/FDE/ColF  at 5s horizon.")
    lines.append("=" * 120)

    path = out / "scenario_12_ft_results.txt"
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())
    print(f"[wrote] {path}", flush=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--infer-only", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    split = _write_split(out)
    print(f"[split] {split}  ({len(SCENARIOS)} sequences)", flush=True)

    if not args.skip_infer:
        _run_infer(out, split, args.batch_size)
    else:
        _symlink_or_copy_test_preds(out / "preds")

    if args.infer_only:
        return

    _score(out, args.workers)  # also writes summary_table_parallel.*
    per_scene = _score_per_scenario(out)
    (out / "per_scenario.json").write_text(json.dumps(per_scene, indent=2) + "\n")

    # Frame-weighted aggregate from per-scenario (robust vs empty parallel rows)
    import numpy as np

    agg_rows = []
    for mid in FT_METHODS:
        ades = {f"{h:g}s": [] for h in HORIZONS}
        fdes = {f"{h:g}s": [] for h in HORIZONS}
        cols = {f"{h:g}s": [] for h in HORIZONS}
        n_tot = 0
        for sc in per_scene:
            mm = sc["methods"].get(mid)
            if not mm:
                continue
            n = int(mm["n"])
            n_tot += n
            for h in HORIZONS:
                hk = f"{h:g}s"
                ades[hk].extend([mm["ADE"][hk]] * n)
                fdes[hk].extend([mm["FDE"][hk]] * n)
                cols[hk].extend([mm["ColF"][hk]] * n)
        if n_tot == 0:
            continue
        agg_rows.append(
            {
                "method": mid,
                "n": n_tot,
                "ADE": {k: float(np.mean(v)) for k, v in ades.items()},
                "FDE": {k: float(np.mean(v)) for k, v in fdes.items()},
                "ColF": {k: float(np.mean(v)) for k, v in cols.items()},
            }
        )
    (out / "aggregate_ft.json").write_text(
        json.dumps({"rows": agg_rows}, indent=2) + "\n"
    )
    _write_report(out, per_scene, {"rows": agg_rows})


if __name__ == "__main__":
    main()
