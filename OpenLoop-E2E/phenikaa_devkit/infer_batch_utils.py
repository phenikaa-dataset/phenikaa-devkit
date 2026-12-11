"""Batch helpers for Phenikaa infer runners (--batch-size)."""

from __future__ import annotations

from typing import Any, Callable, Iterator, Sequence

import torch

_DD_CAT_KEYS = (
    "img",
    "projection_mat",
    "image_wh",
    "focal",
    "timestamp",
    "gt_ego_fut_cmd",
    "ego_status",
)
_VAD_CAT_KEYS = (
    "img",
    "ego_his_trajs",
    "ego_fut_cmd",
    "ego_lcf_feat",
    "ego_fut_trajs",
)


def chunked(items: Sequence, n: int) -> Iterator[list]:
    n = max(1, int(n))
    items = list(items)
    for i in range(0, len(items), n):
        yield items[i : i + n]


def _cat(samples: list[dict], keys: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in keys:
        if k in samples[0]:
            out[k] = torch.cat([s[k] for s in samples], dim=0)
    return out


def _collect_lists(samples: list[dict], out: dict, keys: Sequence[str]) -> None:
    for k in keys:
        if k in samples[0]:
            out[k] = [s[k] for s in samples]


def collate_dd_samples(samples: list[dict]) -> dict:
    """Collate diffusiondrive_adapter.build_sample outputs (each has batch dim 1)."""
    out = _cat(samples, _DD_CAT_KEYS)
    out["img_metas"] = [m for s in samples for m in s["img_metas"]]
    _collect_lists(samples, out, ("frame_id", "command"))
    return out


def collate_vad_samples(samples: list[dict]) -> dict:
    """Collate vad_style_adapter.build_sample outputs (each has batch dim 1)."""
    out = _cat(samples, _VAD_CAT_KEYS)
    out["img_metas"] = [m for s in samples for m in s["img_metas"]]
    _collect_lists(samples, out, ("frame_id", "command", "image_hw"))
    return out


def collate_image_ego(batches: list[dict]) -> dict:
    """Stack FPD/DrivoR build_batch_from_frame outputs (image, ego_status)."""
    out = _cat(batches, ("image", "ego_status"))
    if "command" in batches[0]:
        out["commands"] = [int(b["command"]) for b in batches]
    _collect_lists(batches, out, ("frame_id",))
    if "frame_id" in out:
        out["frame_ids"] = out.pop("frame_id")
    return out


def free_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_sparse_temporal(model) -> None:
    """Drop SparseDrive/DiffusionDrive instance caches (batched frames are independent)."""
    for path in (
        ("head", "det_head", "instance_bank"),
        ("head", "map_head", "instance_bank"),
        ("head", "motion_plan_head", "instance_queue"),
    ):
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "reset"):
            obj.reset()


def run_chunk_safe(
    fn: Callable[[list], list],
    frame_ids: list,
    *,
    tag: str = "",
) -> list[tuple[Any, Any, Exception | None]]:
    """Run fn(frame_ids) once; on failure retry each frame alone.

    fn returns one result per frame id. Returns [(frame_id, result|None, exc|None)].
    """
    if len(frame_ids) > 1:
        try:
            outs = fn(frame_ids)
            if len(outs) != len(frame_ids):
                raise RuntimeError(f"expected {len(frame_ids)} outputs, got {len(outs)}")
            return [(f, o, None) for f, o in zip(frame_ids, outs)]
        except Exception as exc:
            print(
                f"[warn] {tag} batch of {len(frame_ids)} failed ({exc}); "
                "falling back to per-frame",
                flush=True,
            )
            free_cuda()
    rows: list[tuple[Any, Any, Exception | None]] = []
    for fid in frame_ids:
        try:
            rows.append((fid, fn([fid])[0], None))
        except Exception as exc:
            rows.append((fid, None, exc))
    return rows
