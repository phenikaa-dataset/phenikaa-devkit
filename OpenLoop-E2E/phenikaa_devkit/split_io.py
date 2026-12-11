"""DATA_SPLIT helpers (Train/Val/Test.txt = DATASET/sequence_id per line)."""

from __future__ import annotations

import json
from pathlib import Path


def read_split(path: str | Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ds, seq = line.split("/", 1)
        rows.append((ds.strip(), seq.strip()))
    return rows


def split_by_dataset(rows: list[tuple[str, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ds, seq in rows:
        out.setdefault(ds, []).append(seq)
    return out


def resolve_sequences(
    *,
    root: Path,
    split: Path | None,
    dataset: str | None,
    max_sequences: int = 0,
    calib_dir: Path | None = None,
):
    """Return list[PhenikaaSequence] from --split or --dataset."""
    from phenikaa_devkit.dataset import PhenikaaDataset, PhenikaaSequence

    if split is not None:
        rows = read_split(split)
        if dataset:
            rows = [(d, s) for d, s in rows if d == dataset]
        seqs = []
        for d, s in rows:
            seq = PhenikaaSequence(root, d, s)
            if seq.path.is_dir():
                seqs.append(seq)
            else:
                print(f"[split skip-missing] {d}/{s}")
        if max_sequences > 0:
            seqs = seqs[:max_sequences]
        return seqs

    if not dataset:
        raise ValueError("need --dataset or --split")
    ds = PhenikaaDataset(root, calib_dir=calib_dir) if calib_dir else PhenikaaDataset(root)
    seqs = ds.sequences(dataset)
    if max_sequences > 0:
        seqs = seqs[:max_sequences]
    return seqs


def load_match_frames(
    match_pred_root: Path | None,
    dataset: str,
    sequence_id: str,
    extra_names: tuple[str, ...] = (),
) -> list[str] | None:
    if match_pred_root is None:
        return None
    names = extra_names + (
        "predictions_anchor.json",
        "predictions_prix.json",
        "predictions_diffusiondrive.json",
        "predictions_sparsedrive.json",
        "predictions_sparsedrive_base.json",
        "predictions_fpd_drive.json",
        "predictions_drivor.json",
        "predictions_ssr.json",
        "predictions_vad_tiny.json",
        "predictions_vad_tiny_ft.json",
        "predictions_wa_jepa.json",
    )
    roots = Path(match_pred_root)
    # Prefer flat seq layout, then legacy DATASET/seq.
    candidates = [
        roots / sequence_id,
        roots / dataset / sequence_id,
    ]
    for seq_dir in candidates:
        for name in names:
            pref = seq_dir / name
            if pref.is_file():
                return [r["frame_id"] for r in json.loads(pref.read_text())]
    return None


def write_anchor_frames(
    *,
    rows: list[tuple[str, str]],
    data_root: Path,
    out_root: Path,
    stride: int = 10,
    min_frame_index: int = 5,
    max_frames: int = 20,
    flat_seq: bool = True,
) -> Path:
    """Write predictions_anchor.json per Test sequence (shared frame list)."""
    from phenikaa_devkit.dataset import PhenikaaSequence
    from phenikaa_devkit.pred_io import write_seq_index

    out_root = Path(out_root)
    n = 0
    kept: list[tuple[str, str]] = []
    for dataset, seq_id in rows:
        seq = PhenikaaSequence(data_root, dataset, seq_id)
        if not seq.path.is_dir():
            print(f"[anchor skip-missing] {dataset}/{seq_id}")
            continue
        frames = seq.frame_ids("lidar")
        use = frames[min_frame_index::stride]
        if max_frames > 0:
            use = use[:max_frames]
        items = [{"frame_id": fid} for fid in use]
        d = (out_root / seq_id) if flat_seq else (out_root / dataset / seq_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "predictions_anchor.json").write_text(json.dumps(items, indent=2))
        if flat_seq:
            (d / "dataset.txt").write_text(dataset + "\n")
        kept.append((dataset, seq_id))
        n += len(items)
    if flat_seq:
        write_seq_index(out_root / "seq_index.json", kept)
    meta = {
        "n_sequences": len(kept),
        "n_frames": n,
        "stride": stride,
        "min_frame_index": min_frame_index,
        "max_frames": max_frames,
        "flat_seq": bool(flat_seq),
    }
    (out_root / "anchor_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[anchor] wrote {n} frames across {len(kept)} sequences "
        f"(flat_seq={flat_seq}) -> {out_root}"
    )
    return out_root
