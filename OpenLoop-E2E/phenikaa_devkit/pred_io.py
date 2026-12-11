"""Shared prediction I/O: flat seq folders + per-frame .npy.

Layout (benchmark default):
  <out>/<seq_id>/
    {frame_id}_traj_xy_<tag>.npy
    predictions_<tag>.json

No DATASET_YYYYMMDD nesting — 600 Test sequences are flat by sequence_id.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def pred_out_dir(
    out_root: Path,
    *,
    dataset: str,
    sequence_id: str,
    flat_seq: bool = True,
) -> Path:
    out_root = Path(out_root)
    if flat_seq:
        return out_root / sequence_id
    return out_root / dataset / sequence_id


def save_frame_npy(
    out_dir: Path,
    *,
    frame_id: str,
    tag: str,
    traj_xy: Any,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{frame_id}_traj_xy_{tag}.npy"
    np.save(path, np.asarray(traj_xy, dtype=np.float32))
    return path


def save_predictions_json(
    out_dir: Path,
    *,
    tag: str,
    results: list[dict],
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"predictions_{tag}.json"
    path.write_text(json.dumps(results, indent=2))
    return path


def write_seq_index(path: Path, rows: list[tuple[str, str]]) -> Path:
    """Write {seq_id: dataset} map for flat-layout scoring."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {seq: ds for ds, seq in rows}
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    return path


def load_seq_index(path: Path | None) -> dict[str, str]:
    if path is None or not Path(path).is_file():
        return {}
    raw = json.loads(Path(path).read_text())
    return {str(k): str(v) for k, v in raw.items()}


def iter_pred_sequences(
    pred_root: Path,
    *,
    flat_seq: bool,
    seq_index: dict[str, str] | None = None,
    dataset: str | None = None,
) -> list[tuple[str, str, Path]]:
    """Return list of (dataset, sequence_id, seq_dir)."""
    pred_root = Path(pred_root)
    out: list[tuple[str, str, Path]] = []
    if flat_seq:
        idx = seq_index or {}
        for seq_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
            seq_id = seq_dir.name
            if seq_id in ("scores", "anchor", "preds"):
                continue
            ds = idx.get(seq_id)
            if ds is None:
                # fallback: look for sidecar
                side = seq_dir / "dataset.txt"
                if side.is_file():
                    ds = side.read_text().strip()
            if ds is None:
                continue
            if dataset and ds != dataset:
                continue
            out.append((ds, seq_id, seq_dir))
        return out

    datasets = (
        [dataset]
        if dataset
        else sorted(
            p.name
            for p in pred_root.iterdir()
            if p.is_dir() and p.name.startswith("DATASET_")
        )
    )
    for dname in datasets:
        pred_ds = pred_root / dname
        if not pred_ds.is_dir():
            continue
        for seq_dir in sorted(p for p in pred_ds.iterdir() if p.is_dir()):
            out.append((dname, seq_dir.name, seq_dir))
    return out
