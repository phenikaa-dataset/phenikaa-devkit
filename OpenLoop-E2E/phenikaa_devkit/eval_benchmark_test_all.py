#!/usr/bin/env python3
"""Benchmark planning methods on DATA_SPLIT/Test (600 seq) — base + FT p2f5@2Hz.

Protocol (same as Phenikaa FT training):
  past 2s (need ≥20 lidar frames @10Hz) → future 5s @ 2Hz (10 poses, dt=0.5s)
  keyframe stride 0.5s (lidar stride=5), t0 window [2s, 15s] → max_frames=27
  GT = SLAM ego_pose | metrics = ADE / FDE / Collision

Default methods (10):
  SparseDrive, DiffusionDrive, TinyVAD, FPD-Drive, DrivoR  ×  {base, FT}

Layout (flat 600 sequences — no DATASET_YYYYMMDD nesting):
  <out>/
    meta.json
    seq_index.json          # {seq_id: dataset}
    anchor/<seq_id>/predictions_anchor.json
    preds/<method_id>/<seq_id>/
      {frame}_traj_xy_<tag>.npy
      predictions_<tag>.json
    scores/<method_id>/     # ade_fde + col_full + col_front
    summary_table.json
    summary_table.md
    run.log

Example:
  conda activate OPC
  cd "/media/server-03/8TB_03/PHENIKAA DATASET"
  export PYTHONPATH="$PWD:$PYTHONPATH"
  bash phenikaa_devkit/run_benchmark_test_all.sh

Smoke (2 sequences):
  bash phenikaa_devkit/run_benchmark_test_all.sh --max-sequences 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = ROOT / "outputs" / "seq_distribution" / "DATA_SPLIT" / "Test.txt"
DEFAULT_OUT = ROOT / "outputs" / "benchmark_test_p2f5_2hz_flat"
DEFAULT_DATA = Path("/media/server-03/8TB_03/11_11_2026_All_Sequences")
DEFAULT_CALIB = ROOT / "Tutorials" / "Calib_Information"
FT_ROOT = ROOT / "outputs" / "phenikaa_ft_p2f5_2hz"

# Training-matched sampling @ ~10 Hz lidar (20s clip):
#   t0 ∈ [2s, 15s] @ 0.5s  → need past 2s + future 5s GT (same as infos build)
DEFAULT_STRIDE = 5          # 0.5 s
DEFAULT_MIN_FRAME = 20      # ≥ past 2 s
DEFAULT_MAX_FRAMES = 27     # t0 last ≈ 2 + 26*0.5 = 15.0 s

# method_id -> infer/score config
METHODS: dict[str, dict] = {
    "sparsedrive_base": {
        "family": "sparsedrive",
        "label": "SparseDrive base",
        "pred_name": "predictions_sparsedrive_base.json",
        "axis": "y_-x",
        "kind": "base",
    },
    "sparsedrive_ft": {
        "family": "sparsedrive",
        "label": "SparseDrive FT p2f5 12e",
        "pred_name": "predictions_sparsedrive_ft.json",
        "axis": "xy",
        "kind": "ft",
    },
    "diffusiondrive_base": {
        "family": "diffusiondrive",
        "label": "DiffusionDrive base",
        "pred_name": "predictions_diffusiondrive.json",
        "axis": "y_-x",
        "kind": "base",
        "tag": "diffusiondrive",
    },
    "diffusiondrive_ft": {
        "family": "diffusiondrive",
        "label": "DiffusionDrive FT p2f5 12e",
        "pred_name": "predictions_diffusiondrive.json",
        "axis": "y_-x",
        "kind": "ft",
        "tag": "diffusiondrive",
    },
    "fpd_base": {
        "family": "fpd",
        "label": "FPD-Drive base",
        "pred_name": "predictions_fpd_drive.json",
        "axis": "xy",
        "kind": "base",
    },
    "fpd_ft": {
        "family": "fpd",
        "label": "FPD-Drive FT p2f5 12e",
        "pred_name": "predictions_fpd_drive.json",
        "axis": "xy",
        "kind": "ft",
    },
    "drivor_base": {
        "family": "drivor",
        "label": "DrivoR base",
        "pred_name": "predictions_drivor.json",
        "axis": "xy",
        "kind": "base",
    },
    "drivor_ft": {
        "family": "drivor",
        "label": "DrivoR FT p2f5 12e",
        "pred_name": "predictions_drivor.json",
        "axis": "xy",
        "kind": "ft",
    },
    "vad_tiny_base": {
        "family": "vad",
        "label": "TinyVAD base",
        "pred_name": "predictions_vad_tiny.json",
        "axis": "y_-x",
        "kind": "base",
        "tag": "vad_tiny",
    },
    "vad_tiny_ft": {
        "family": "vad",
        "label": "TinyVAD FT p2f5 12e",
        "pred_name": "predictions_vad_tiny_ft.json",
        # Phenikaa FT is x-forward (same as GT); do NOT apply nuScenes y_-x.
        "axis": "xy",
        "kind": "ft",
        "tag": "vad_tiny_ft",
    },
}

# Default = 5 families × base/FT
CORE_METHODS: list[str] = [
    "sparsedrive_base",
    "sparsedrive_ft",
    "diffusiondrive_base",
    "diffusiondrive_ft",
    "vad_tiny_base",
    "vad_tiny_ft",
    "fpd_base",
    "fpd_ft",
    "drivor_base",
    "drivor_ft",
]


def _resolve_ckpt(*candidates: Path) -> Path:
    for c in candidates:
        if c.is_file() or c.is_symlink():
            return c.resolve()
    raise FileNotFoundError(
        "missing checkpoint; tried:\n  " + "\n  ".join(str(c) for c in candidates)
    )


def _py() -> str:
    return sys.executable


def _py_for(family: str) -> str:
    """VAD was FT'd under conda env `vad` (full mmcv CUDA ops). Prefer it."""
    if family == "vad":
        vad_py = Path("/home/server-03/miniconda3/envs/vad/bin/python")
        if vad_py.is_file():
            return str(vad_py)
    return sys.executable


def _env_for(family: str) -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(ROOT)]
    if family == "sparsedrive":
        paths.append(str(ROOT / "methods" / "SparseDrive"))
    elif family == "diffusiondrive":
        paths.append(str(ROOT / "methods" / "DiffusionDrive"))
    elif family == "fpd":
        paths.append(str(ROOT / "methods" / "FPD-Drive"))
    elif family == "drivor":
        paths.append(str(ROOT / "methods" / "DrivoR"))
    elif family == "vad":
        paths.append(str(ROOT / "methods" / "TinyVAD"))
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")])
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        print("$ " + " ".join(cmd), flush=True)
        p = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\n[exit {p.returncode}]\n")
        return int(p.returncode)


def _drop_batch_size(argv: list[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == "--batch-size":
            skip = True
            continue
        out.append(a)
    return out


def build_infer_cmd(
    method_id: str,
    *,
    args: argparse.Namespace,
    pred_out: Path,
    anchor: Path,
    split_path: Path,
) -> tuple[list[str], Path, dict[str, str]]:
    m = METHODS[method_id]
    family = m["family"]
    env = _env_for(family)
    # Always absolute: infer runners chdir into SparseDrive / DD / SSR.
    common = [
        "--root",
        str(Path(args.data_root).resolve()),
        "--split",
        str(Path(split_path).resolve()),
        "--out",
        str(Path(pred_out).resolve()),
        "--match-pred-root",
        str(Path(anchor).resolve()),
        "--stride",
        str(args.stride),
        "--min-frame-index",
        str(args.min_frame_index),
        "--max-frames",
        str(args.max_frames),
    ]
    if args.max_sequences > 0:
        common += ["--max-sequences", str(args.max_sequences)]
    common += ["--batch-size", str(args.batch_size)]

    if family == "sparsedrive":
        cwd = ROOT / "methods" / "SparseDrive"
        if m["kind"] == "base":
            cfg = ROOT / "methods/SparseDrive/projects/configs/sparsedrive_small_stage2.py"
            ckpt = _resolve_ckpt(ROOT / "models/SparseDrive/base.pth", ROOT / "methods/SparseDrive/ckpt/sparsedrive_stage2.pth")
            tag = "sparsedrive_base"
        else:
            cfg = (
                ROOT
                / "methods/SparseDrive/projects/configs/sparsedrive_small_stage2_phenikaa_ft_runtime.py"
            )
            ckpt = _resolve_ckpt(
                ROOT / "models/SparseDrive/ft12e.pth",
                FT_ROOT / "sparsedrive_stage2_ft_12e/latest.pth",
                FT_ROOT / "sparsedrive_stage2_ft_12e/iter_32844.pth",
            )
            tag = "sparsedrive_ft"
        cmd = [
            _py(),
            "-m",
            "phenikaa_devkit.run_sparsedrive_infer",
            "--calib",
            str(args.calib),
            "--config",
            str(cfg),
            "--checkpoint",
            str(ckpt),
            "--tag",
            tag,
            *common,
        ]
        return cmd, cwd, env

    if family == "diffusiondrive":
        cwd = ROOT / "methods" / "DiffusionDrive"
        if m["kind"] == "base":
            cfg = (
                ROOT
                / "methods/DiffusionDrive/projects/configs/diffusiondrive_configs/diffusiondrive_small_stage2.py"
            )
            ckpt = _resolve_ckpt(
                ROOT / "models/DiffusionDrive/base.pth",
                ROOT / "methods/DiffusionDrive/ckpt/diffusiondrive_nusc_stage2.pth",
            )
        else:
            cfg = (
                ROOT
                / "methods/DiffusionDrive/projects/configs/diffusiondrive_configs/diffusiondrive_small_stage2_phenikaa_ft_runtime.py"
            )
            ckpt = _resolve_ckpt(
                ROOT / "models/DiffusionDrive/ft12e.pth",
                FT_ROOT / "diffusiondrive_stage2_ft_12e/latest.pth",
                FT_ROOT / "diffusiondrive_stage2_ft_12e/iter_32844.pth",
            )
        cmd = [
            _py(),
            "-m",
            "phenikaa_devkit.run_diffusiondrive_infer",
            "--calib",
            str(args.calib),
            "--config",
            str(cfg),
            "--checkpoint",
            str(ckpt),
            "--tag",
            m.get("tag", "diffusiondrive"),
            *common,
        ]
        return cmd, cwd, env

    if family == "fpd":
        cwd = ROOT
        cmd = [
            _py(),
            "-m",
            "phenikaa_devkit.run_fpd_phenikaa_infer",
            "--load-from",
            str(_resolve_ckpt(ROOT / "models/FPD-Drive/base.pt", ROOT / "methods/FPD-Drive/checkpoints/release/pro_v1.pt")),
            "--fut-ts",
            "10",
            *common,
        ]
        if m["kind"] == "ft":
            cmd += [
                "--ckpt",
                str(
                    _resolve_ckpt(
                        ROOT / "models/FPD-Drive/ft12e.pth",
                        FT_ROOT / "fpd_pro_v1_ft_12e/epoch_12.pth",
                        FT_ROOT / "fpd_pro_v1_ft_12e/latest.pth",
                    )
                ),
            ]
        return cmd, cwd, env

    if family == "drivor":
        cwd = ROOT
        cmd = [
            _py(),
            "-m",
            "phenikaa_devkit.run_drivor_phenikaa_infer",
            "--load-from",
            str(_resolve_ckpt(ROOT / "models/DrivoR/base.pth", ROOT / "methods/DrivoR/checkpoints/drivor_Nav1_25epochs.pth")),
            "--fut-ts",
            "10",
            *common,
        ]
        if m["kind"] == "ft":
            cmd += [
                "--ckpt",
                str(
                    _resolve_ckpt(
                        ROOT / "models/DrivoR/ft12e.pth",
                        FT_ROOT / "drivor_nav1_ft_12e_6cam/epoch_12.pth",
                        FT_ROOT / "drivor_nav1_ft_12e_6cam/latest.pth",
                    )
                ),
            ]
        return cmd, cwd, env


    if family == "vad":
        cwd = ROOT / "methods" / "TinyVAD"
        if m["kind"] == "base":
            cfg = ROOT / "methods/TinyVAD/projects/configs/VAD/VAD_tiny_stage_2.py"
            ckpt = _resolve_ckpt(ROOT / "models/TinyVAD/base.pth", ROOT / "methods/TinyVAD/ckpts/VAD_tiny.pth")
        else:
            cfg = ROOT / "methods/TinyVAD/projects/configs/VAD/VAD_tiny_phenikaa_ft.py"
            # Prefer explicit epoch_12 (completed FT); latest may lag if a 2nd run is mid-flight.
            ckpt = _resolve_ckpt(
                ROOT / "models/TinyVAD/ft12e.pth",
                FT_ROOT / "vad_tiny_ft_12e_stable/latest.pth",
                FT_ROOT / "vad_tiny_ft_12e_stable/epoch_12.pth",
                FT_ROOT / "vad_tiny_ft_12e/epoch_12.pth",
                FT_ROOT / "vad_tiny_ft_12e/latest.pth",
                FT_ROOT / "vad_tiny_ft_12e/epoch_11.pth",
            )
        cmd = [
            _py_for("vad"),
            "-m",
            "phenikaa_devkit.run_vad_style_infer",
            "--model",
            "vad",
            "--calib",
            str(args.calib),
            "--config",
            str(cfg),
            "--checkpoint",
            str(ckpt),
            "--tag",
            m.get("tag", "vad_tiny"),
            *common,
        ]
        return cmd, cwd, env



    raise KeyError(method_id)


def score_method(
    method_id: str,
    *,
    args: argparse.Namespace,
    pred_root: Path,
    score_dir: Path,
    log: Path,
) -> dict:
    m = METHODS[method_id]
    score_dir.mkdir(parents=True, exist_ok=True)
    env = _env_for("sparsedrive")  # only need shapely/numpy; PYTHONPATH=ROOT
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    ade_out = score_dir / "ade_fde.json"
    col_full = score_dir / "l2_collision_fullbox_1934.json"
    col_front = score_dir / "l2_collision_front_1934.json"

    cmds = [
        [
            _py(),
            "-m",
            "phenikaa_devkit.eval_ade_fde",
            "--data-root",
            str(args.data_root),
            "--pred-root",
            str(pred_root),
            "--pred-name",
            m["pred_name"],
            "--pred-axis",
            m["axis"],
            "--horizons",
            "1,2,3,4,5",
            "--dt",
            "0.5",
            "--gt-source",
            "slam",
            "--out",
            str(ade_out),
            "--flat-seq",
            "--seq-index",
            str(Path(args.out).resolve() / "seq_index.json"),
        ],
        [
            _py(),
            "-m",
            "phenikaa_devkit.eval_planning_l2_collision",
            "--data-root",
            str(args.data_root),
            "--pred-root",
            str(pred_root),
            "--horizons",
            "1,2,3,4,5",
            "--dt",
            "0.5",
            "--gt-source",
            "slam",
            "--collision-mode",
            "full",
            "--out",
            str(col_full),
            "--flat-seq",
            "--seq-index",
            str(Path(args.out).resolve() / "seq_index.json"),
        ],
        [
            _py(),
            "-m",
            "phenikaa_devkit.eval_planning_l2_collision",
            "--data-root",
            str(args.data_root),
            "--pred-root",
            str(pred_root),
            "--horizons",
            "1,2,3,4,5",
            "--dt",
            "0.5",
            "--gt-source",
            "slam",
            "--collision-mode",
            "hood_front",
            "--out",
            str(col_front),
            "--flat-seq",
            "--seq-index",
            str(Path(args.out).resolve() / "seq_index.json"),
        ],
    ]
    for cmd in cmds:
        rc = _run(cmd, cwd=ROOT, env=env, log=log)
        if rc != 0:
            print(f"[warn] score step failed rc={rc} for {method_id}", flush=True)

    return {
        "ade_fde": str(ade_out),
        "col_full": str(col_full),
        "col_front": str(col_front),
    }


def _pick_method_key(col_report: dict, pred_name: str) -> str | None:
    """Find which METHODS key in collision report has n_eval>0."""
    datasets = col_report.get("datasets", {})
    for _dname, ds in datasets.items():
        for mk, md in ds.items():
            if isinstance(md, dict) and md.get("n_eval", 0) > 0:
                return mk
    return Path(pred_name).stem.replace("predictions_", "") or None


def collect_summary(out_root: Path, method_ids: list[str]) -> dict:
    hs = ["1s", "2s", "3s", "4s", "5s"]
    summary = {
        "ego_box": {"L": 4.750, "W": 1.934},
        "horizons_s": [1, 2, 3, 4, 5],
        "dt_s": 0.5,
        "gt_source": "slam",
        "protocol": "past2s_future5s_2Hz",
        "methods": {},
    }
    for mid in method_ids:
        m = METHODS[mid]
        score_dir = out_root / "scores" / mid
        ade_path = score_dir / "ade_fde.json"
        full_path = score_dir / "l2_collision_fullbox_1934.json"
        front_path = score_dir / "l2_collision_front_1934.json"
        row: dict = {"label": m["label"], "axis": m["axis"], "kind": m["kind"]}
        if ade_path.is_file():
            ade = json.loads(ade_path.read_text())
            agg = ade.get("summary", ade).get("aggregate", {})
            if agg:
                row["n"] = ade.get("summary", ade).get("n_samples")
                row["ADE"] = {h: agg[h]["ADE_m"] for h in hs + ["Avg"] if h in agg}
                row["FDE"] = {h: agg[h]["FDE_m"] for h in hs + ["Avg"] if h in agg}
        if full_path.is_file():
            full = json.loads(full_path.read_text())
            mk = _pick_method_key(full, m["pred_name"])
            col = {h: [] for h in hs}
            n_tot = 0
            for ds in full.get("datasets", {}).values():
                if mk and mk in ds and ds[mk].get("n_eval", 0) > 0:
                    md = ds[mk]
                    n = int(md["n_eval"])
                    n_tot += n
                    for h in hs:
                        col[h].append((md["collision_pct"][h], n))
            if n_tot:
                row["n_col"] = n_tot
                row["Col_fullbox"] = {
                    h: sum(v * n for v, n in col[h]) / n_tot for h in hs
                }
                row["Col_fullbox"]["Avg"] = sum(row["Col_fullbox"][h] for h in hs) / len(hs)
        if front_path.is_file():
            front = json.loads(front_path.read_text())
            mk = _pick_method_key(front, m["pred_name"])
            col = {h: [] for h in hs}
            n_tot = 0
            for ds in front.get("datasets", {}).values():
                if mk and mk in ds and ds[mk].get("n_eval", 0) > 0:
                    md = ds[mk]
                    n = int(md["n_eval"])
                    n_tot += n
                    for h in hs:
                        col[h].append((md["collision_pct"][h], n))
            if n_tot:
                row["Col_front"] = {
                    h: sum(v * n for v, n in col[h]) / n_tot for h in hs
                }
                row["Col_front"]["Avg"] = sum(row["Col_front"][h] for h in hs) / len(hs)
        summary["methods"][mid] = row
    return summary


def write_markdown(summary: dict, path: Path) -> None:
    hs = ["1s", "2s", "3s", "4s", "5s"]
    lines = [
        "# Benchmark Test p2f5@2Hz — ADE / FDE / Col",
        "",
        f"Protocol: {summary.get('protocol')} | ego {summary['ego_box']['L']}×{summary['ego_box']['W']} | GT={summary['gt_source']} | dt={summary.get('dt_s', 0.5)}s",
        "",
        "## ADE / FDE (m)",
        "",
        "| method | ADE@1 | @2 | @3 | @4 | @5 | Avg | FDE@1 | @2 | @3 | @4 | @5 | Avg | n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, row in summary["methods"].items():
        ade = row.get("ADE", {})
        fde = row.get("FDE", {})
        if not ade:
            lines.append(
                f"| {row.get('label', mid)} | — | | | | | | | | | | | | {row.get('n', '')} |"
            )
            continue
        cells = [row.get("label", mid)]
        for h in hs + ["Avg"]:
            cells.append(f"{ade.get(h, float('nan')):.3f}")
        for h in hs + ["Avg"]:
            cells.append(f"{fde.get(h, float('nan')):.3f}")
        cells.append(str(row.get("n", "")))
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Col_fullbox / Col_front (%)",
        "",
        "| method | ColF@1 | @2 | @3 | @4 | @5 | Avg | ColH@1 | @2 | @3 | @4 | @5 | Avg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, row in summary["methods"].items():
        cf = row.get("Col_fullbox", {})
        ch = row.get("Col_front", {})
        if not cf:
            lines.append(f"| {row.get('label', mid)} | — |")
            continue
        cells = [row.get("label", mid)]
        for h in hs + ["Avg"]:
            cells.append(f"{cf.get(h, float('nan')):.2f}")
        for h in hs + ["Avg"]:
            cells.append(f"{ch.get(h, float('nan')):.2f}")
        lines.append("| " + " | ".join(cells) + " |")

    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Eval 5 OpenLoop methods on Test (base+FT, p2f5@2Hz)"
    )
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--min-frame-index", type=int, default=DEFAULT_MIN_FRAME)
    ap.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    ap.add_argument("--max-sequences", type=int, default=0, help="0=all Test (600)")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="infer batch size per forward (1 = original per-frame behavior)",
    )
    ap.add_argument(
        "--methods",
        default="all",
        help="comma list of method ids, or 'all' (=5 families base+FT), only",
    )
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--skip-score", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    if args.score_only:
        args.skip_infer = True

    raw = args.methods.strip().lower()
    if raw == "all":
        method_ids = list(CORE_METHODS)
    elif raw in ("all_ext", "all_extended"):
        method_ids = list(METHODS.keys())
    else:
        method_ids = [x.strip() for x in args.methods.split(",") if x.strip()]
    for mid in method_ids:
        if mid not in METHODS:
            raise SystemExit(f"unknown method {mid}; choose from {list(METHODS)}")

    args.data_root = Path(args.data_root).resolve()
    args.calib = Path(args.calib).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    anchor = out / "anchor"
    preds = out / "preds"
    scores = out / "scores"
    log = out / "run.log"

    split_path = Path(args.split).resolve()
    if args.max_sequences > 0:
        from phenikaa_devkit.split_io import read_split

        rows = read_split(split_path)[: args.max_sequences]
        split_path = out / "split_smoke.txt"
        split_path.write_text("\n".join(f"{d}/{s}" for d, s in rows) + "\n")

    meta = {
        "split": str(Path(args.split).resolve()),
        "split_used": str(split_path),
        "data_root": str(args.data_root),
        "out": str(out),
        "ft_root": str(FT_ROOT),
        "methods": method_ids,
        "protocol": {
            "name": "past2s_future5s_2Hz",
            "past_s": 2.0,
            "future_s": 5.0,
            "traj_hz": 2.0,
            "stride_lidar": args.stride,
            "stride_s": args.stride * 0.1,
            "min_frame_index": args.min_frame_index,
            "max_frames": args.max_frames,
            "horizons_s": [1, 2, 3, 4, 5],
            "dt_s": 0.5,
            "gt_source": "slam",
            "ego_box": "4.750 x 1.934",
            "flat_seq": True,
            "t0_window_s": [2.0, 15.0],
            "npy": "{frame}_traj_xy_<tag>.npy per sequence",
            "note": "matches Phenikaa FT p2f5@2Hz training; t0 in [2s,15s] on 20s clips; flat seq",
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    from phenikaa_devkit.split_io import read_split, write_anchor_frames

    rows = read_split(split_path)
    n_m = len(method_ids)
    print("=" * 72, flush=True)
    print("[benchmark] Phenikaa Test eval — ADE/FDE/Collision", flush=True)
    print(
        f"[benchmark] protocol=past2s/future5s@2Hz  "
        f"stride={args.stride} (~{args.stride * 0.1:.1f}s)  "
        f"min_frame={args.min_frame_index}  max_frames={args.max_frames}",
        flush=True,
    )
    print(f"[benchmark] sequences={len(rows)}  methods={n_m}", flush=True)
    print(f"[benchmark] out={out}", flush=True)
    print("=" * 72, flush=True)
    for i, mid in enumerate(method_ids, 1):
        print(f"  [{i:02d}/{n_m:02d}] {METHODS[mid]['label']}  ({mid})", flush=True)

    if not args.skip_infer:
        print("\n----- ANCHOR frames (shared, flat seq) -----", flush=True)
        write_anchor_frames(
            rows=rows,
            data_root=args.data_root,
            out_root=anchor,
            stride=args.stride,
            min_frame_index=args.min_frame_index,
            max_frames=args.max_frames,
            flat_seq=True,
        )
        # Promote seq_index to out root for scoring / later npy reads.
        src_idx = anchor / "seq_index.json"
        if src_idx.is_file():
            (out / "seq_index.json").write_text(src_idx.read_text())
            for mid in method_ids:
                dst = preds / mid / "seq_index.json"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(src_idx.read_text())

        for i, mid in enumerate(method_ids, 1):
            label = METHODS[mid]["label"]
            pred_out = preds / mid
            pred_out.mkdir(parents=True, exist_ok=True)
            n_existing = len(list(pred_out.rglob(METHODS[mid]["pred_name"])))
            print("\n" + "=" * 72, flush=True)
            print(
                f"===== [{i}/{n_m}] INFER  {label}  ({mid}) =====",
                flush=True,
            )
            print("=" * 72, flush=True)
            if n_existing >= len(rows):
                print(
                    f"[infer skip] {mid} already complete ({n_existing}/{len(rows)} seqs)",
                    flush=True,
                )
                continue
            try:
                cmd, cwd, env = build_infer_cmd(
                    mid,
                    args=args,
                    pred_out=pred_out,
                    anchor=anchor,
                    split_path=split_path,
                )
            except FileNotFoundError as exc:
                print(f"[ERROR] {mid}: {exc}", flush=True)
                continue
            rc = _run(cmd, cwd=cwd, env=env, log=log)
            if rc != 0:
                print(f"[ERROR] infer failed for {mid} rc={rc} (see {log})", flush=True)
            else:
                print(f"[infer done] {label}", flush=True)

    if not args.skip_score:
        for i, mid in enumerate(method_ids, 1):
            label = METHODS[mid]["label"]
            print("\n" + "=" * 72, flush=True)
            print(
                f"===== [{i}/{n_m}] SCORE ADE/FDE/Col  {label}  ({mid}) =====",
                flush=True,
            )
            print("=" * 72, flush=True)
            score_method(
                mid,
                args=args,
                pred_root=preds / mid,
                score_dir=scores / mid,
                log=log,
            )

    summary = collect_summary(out, method_ids)
    (out / "summary_table.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary, out / "summary_table.md")
    print("\n" + "=" * 72, flush=True)
    print(f"[done] summary -> {out / 'summary_table.md'}", flush=True)
    print(f"[done] json    -> {out / 'summary_table.json'}", flush=True)
    print(f"[done] log     -> {log}", flush=True)


if __name__ == "__main__":
    main()
