#!/usr/bin/env python3
"""Run SparseDrive stage2 on Phenikaa 6-pinhole; flat out layout.

  conda activate sparsedrive
  cd SparseDrive
  PYTHONPATH=..:.:$PYTHONPATH python -m phenikaa_devkit.run_sparsedrive_infer \\
    --dataset DATASET_20250923_222222_analyst --stride 10
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SD_ROOT = ROOT / "methods" / "SparseDrive"
CALIB_DEFAULT = Path(
    "/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit/calib information"
)
TAG = "sparsedrive"


def load_model(config_path: Path, ckpt_path: Path, device: torch.device):
    from mmcv import Config
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.models import build_detector

    cfg = Config.fromfile(str(config_path))
    importlib.import_module("projects.mmdet3d_plugin")
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, str(ckpt_path), map_location="cpu")
    model.to(device).eval()
    return model, cfg


def _unpack_one(bbox: dict, sample: dict) -> dict:
    plan = bbox.get("final_planning")
    if plan is None:
        plan = bbox.get("planning")
        if torch.is_tensor(plan):
            cmd = int(sample["command"])
            plan = plan[cmd]
            scores = bbox.get("planning_score")
            if scores is not None:
                mi = int(torch.as_tensor(scores[cmd]).argmax().item())
                plan = plan[mi]
    if torch.is_tensor(plan):
        plan = plan.detach().float().cpu().numpy()
    else:
        plan = np.asarray(plan, dtype=np.float32)

    boxes = bbox.get("boxes_3d")
    scores = bbox.get("scores_3d", bbox.get("scores"))
    n_det = 0
    if boxes is not None and scores is not None:
        scores_np = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
        n_det = int((scores_np > 0.2).sum())

    return {
        "frame_id": sample["frame_id"],
        "command": int(sample["command"]),
        "trajectory_xy_m": plan.astype(np.float32).tolist(),
        "n_det_score_gt_0p2": n_det,
        "model": TAG,
    }


@torch.no_grad()
def infer_batch(model, samples: list[dict], device: torch.device) -> list[dict]:
    from phenikaa_devkit.infer_batch_utils import collate_dd_samples, reset_sparse_temporal

    def to_dev(x):
        return x.to(device) if torch.is_tensor(x) else x

    coll = collate_dd_samples(samples)
    img = to_dev(coll["img"])
    data = {
        "projection_mat": to_dev(coll["projection_mat"]),
        "image_wh": to_dev(coll["image_wh"]),
        "focal": to_dev(coll["focal"]),
        "timestamp": to_dev(coll["timestamp"]),
        "gt_ego_fut_cmd": to_dev(coll["gt_ego_fut_cmd"]),
        "ego_status": to_dev(coll["ego_status"]),
        "img_metas": coll["img_metas"],
    }
    if len(samples) > 1:
        reset_sparse_temporal(model)
    out = model(img=img, **data)
    if len(out) != len(samples):
        raise RuntimeError(f"model returned {len(out)} results for batch {len(samples)}")
    if len(out) > 1 and out[0]["img_bbox"] is out[1]["img_bbox"]:
        raise RuntimeError("head post_process aliased per-sample results")
    return [_unpack_one(out[i]["img_bbox"], s) for i, s in enumerate(samples)]


def infer_one(model, sample: dict, device: torch.device) -> dict:
    return infer_batch(model, [sample], device)[0]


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
        default=ROOT / "Tutorials" / "Calib_Information",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "sparsedrive_base_eval_111111",
    )
    ap.add_argument("--sd-root", type=Path, default=SD_ROOT)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument(
        "--split",
        type=Path,
        default=None,
        help="DATA_SPLIT txt (DATASET/seq per line). Overrides --dataset list.",
    )
    ap.add_argument("--max-sequences", type=int, default=0)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--min-frame-index", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument(
        "--match-pred-root",
        type=Path,
        default=None,
        help="Reuse frame_ids from predictions_*.json under this root",
    )
    ap.add_argument(
        "--tag",
        default=TAG,
        help="Output predictions_<tag>.json (e.g. sparsedrive_base / sparsedrive_ft)",
    )
    ap.add_argument(
        "--flat-seq",
        action="store_true",
        default=True,
        help="Save under <out>/<seq_id>/ (no DATASET_ date folder)",
    )
    ap.add_argument("--no-flat-seq", action="store_false", dest="flat_seq")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()
    bs = max(1, int(args.batch_size))

    sd_root = args.sd_root.resolve()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(sd_root))
    os.chdir(sd_root)

    from phenikaa_devkit.dataset import PhenikaaDataset
    from phenikaa_devkit.diffusiondrive_adapter import build_sample
    from phenikaa_devkit.infer_batch_utils import chunked, run_chunk_safe
    from phenikaa_devkit.split_io import load_match_frames, resolve_sequences

    config = args.config or (sd_root / "projects/configs/sparsedrive_small_stage2.py")
    ckpt = args.checkpoint or (sd_root / "ckpt/sparsedrive_stage2.pth")
    device = torch.device(args.device)

    print(f"[info] sd_root={sd_root}")
    print(f"[info] config={config}")
    print(f"[info] checkpoint={ckpt}")
    model, cfg = load_model(config, ckpt, device)
    print(f"[info] device={device} input_shape={cfg.get('input_shape')}")

    ds = PhenikaaDataset(args.root, calib_dir=args.calib)
    seqs = resolve_sequences(
        root=args.root,
        split=args.split,
        dataset=args.dataset,
        max_sequences=args.max_sequences,
        calib_dir=args.calib,
    )
    print(f"[info] sequences={len(seqs)} stride={args.stride} split={args.split}")

    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    all_lat_ms: list[float] = []
    fwd_lat_ms: list[float] = []
    total_ok = total_err = 0
    run_t0 = time.perf_counter()

    tag = str(args.tag)
    for si, seq in enumerate(seqs, 1):
        frames = seq.frame_ids("lidar")
        use = load_match_frames(args.match_pred_root, seq.dataset, seq.sequence_id)
        if use is None:
            use = frames[args.min_frame_index :: args.stride]
            if args.max_frames and args.max_frames > 0:
                use = use[: args.max_frames]
        if not use:
            continue
        from phenikaa_devkit.pred_io import (
            pred_out_dir,
            save_frame_npy,
            save_predictions_json,
        )

        out_dir = pred_out_dir(
            out_root,
            dataset=seq.dataset,
            sequence_id=seq.sequence_id,
            flat_seq=bool(args.flat_seq),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.flat_seq:
            (out_dir / "dataset.txt").write_text(seq.dataset + "\n")
        results = []
        print(f"[seq {si}/{len(seqs)}] {seq.sequence_id} frames={len(use)}")
        print(f"[info] batch_size={bs}")

        def _run(fids, seq=seq):
            t0 = time.perf_counter()
            samples = [build_sample(ds, seq, f) for f in fids]
            t1 = time.perf_counter()
            preds = infer_batch(model, samples, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            for p in preds:
                p["latency_e2e_ms"] = (t2 - t0) * 1000.0 / len(fids)
                p["latency_forward_ms"] = (t2 - t1) * 1000.0 / len(fids)
            return preds

        for chunk in chunked(use, bs):
            for fid, pred, exc in run_chunk_safe(_run, chunk, tag=seq.sequence_id):
                if exc is not None:
                    total_err += 1
                    print(f"[err] {seq.sequence_id}/{fid}: {exc}")
                    import traceback

                    traceback.print_exception(type(exc), exc, exc.__traceback__)
                    continue
                e2e_ms = pred["latency_e2e_ms"]
                fwd_ms = pred["latency_forward_ms"]
                all_lat_ms.append(e2e_ms)
                fwd_lat_ms.append(fwd_ms)
                pred["model"] = tag
                results.append(pred)
                save_frame_npy(
                    out_dir, frame_id=fid, tag=tag, traj_xy=pred["trajectory_xy_m"]
                )
                total_ok += 1
                if si == 1 or total_ok % 50 == 0:
                    print(
                        f"[ok] {fid} cmd={pred['command']} det~{pred['n_det_score_gt_0p2']} "
                        f"fwd={fwd_ms:.1f}ms e2e={e2e_ms:.1f}ms"
                    )
        save_predictions_json(out_dir, tag=tag, results=results)
        print(f"[done] {seq.sequence_id} -> {len(results)} preds @ {out_dir}")

    summary = {
        "model": tag,
        "dataset": args.dataset,
        "sequences": len(seqs),
        "ok": total_ok,
        "err": total_err,
        "elapsed_s": time.perf_counter() - run_t0,
        "stride": args.stride,
        "batch_size": bs,
        "calib": str(args.calib),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "out": str(out_root),
    }
    if fwd_lat_ms:
        f = np.asarray(fwd_lat_ms)
        e = np.asarray(all_lat_ms)
        summary.update(
            {
                "forward_avg_ms": float(f.mean()),
                "forward_fps": float(1000.0 / f.mean()),
                "e2e_avg_ms": float(e.mean()),
                "e2e_fps": float(1000.0 / e.mean()),
            }
        )
    summary_path = out_root / (args.dataset or "ALL") / f"run_summary_{TAG}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    print("[summary]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
