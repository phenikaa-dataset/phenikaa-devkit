#!/usr/bin/env python3
"""Sequence infer for PhenikaaFPD (pro_v1 / FT) on Phenikaa analyst sets.

Matches the DiffusionDrive / PRIX eval protocol:
  stride=10, min_frame_index=5, max_frames=20, same frame list via --match-pred-root.

Example:
  PYTHONPATH=.:FPD-Drive:$PYTHONPATH python -m phenikaa_devkit.run_fpd_phenikaa_infer \\
    --dataset DATASET_20250923_111111_analyst \\
    --match-pred-root outputs/prix_base_eval_111111 \\
    --out outputs/fpd_base_eval_111111
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FPD_ROOT = ROOT / "methods" / "FPD-Drive"

PHENIKAA_CAM_BY_NUSC = {
    "CAM_FRONT": "CAM_P_F",
    "CAM_FRONT_RIGHT": "CAM_P_FR",
    "CAM_FRONT_LEFT": "CAM_P_FL",
    "CAM_BACK": "CAM_P_B",
    "CAM_BACK_LEFT": "CAM_P_L",
    "CAM_BACK_RIGHT": "CAM_P_R",
}


def build_batch_from_frame(seq, ds, frame_id: str, device: torch.device) -> dict:
    from phenikaa_devkit.dataset import ts_to_us
    from phenikaa_devkit.diffusiondrive_adapter import (
        _cmd_from_future,
        _ego_status_from_poses,
    )
    from phenikaa_devkit.fpd_phenikaa_data import (
        FPD_CAM_ORDER,
        build_ego_status11,
        load_fpd_image,
    )

    frames = seq.frame_ids("lidar")
    timestamps_us = [ts_to_us(f) for f in frames]
    poses = [seq.ego_pose(f) for f in frames]
    t0_us = ts_to_us(frame_id)

    images = []
    for nusc_cam in FPD_CAM_ORDER:
        cam = PHENIKAA_CAM_BY_NUSC[nusc_cam]
        images.append(load_fpd_image(seq.camera_path(cam, frame_id)))
    image = torch.stack(images, dim=0).unsqueeze(0).to(device)

    ego10 = _ego_status_from_poses(poses, timestamps_us, t0_us)
    cmd = _cmd_from_future(poses, timestamps_us, t0_us)
    info = {"ego_status": ego10, "gt_ego_fut_cmd": cmd}
    ego_status = (
        torch.from_numpy(build_ego_status11(info)).float().unsqueeze(0).to(device)
    )
    return {
        "image": image,
        "ego_status": ego_status,
        "command": int(cmd.argmax()),
    }


def load_model(
    *,
    load_from: Path,
    backbone: Path,
    ckpt: Path | None,
    fut_ts: int,
    denoise_steps: int,
    device: torch.device,
):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(FPD_ROOT))
    from phenikaa_devkit.fpd_phenikaa_model import (
        PhenikaaFPD,
        build_phenikaa_cfg,
        load_fpd_checkpoint,
    )

    cfg = build_phenikaa_cfg(
        checkpoint=load_from,
        backbone_weights=backbone,
        fut_ts=fut_ts,
        denoise_steps=denoise_steps,
        num_cams=6,
    )
    model = PhenikaaFPD(cfg).to(device)
    load_fpd_checkpoint(model, load_from, src_poses=8, dst_poses=fut_ts)
    if ckpt is not None and ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        print(
            f"[info] loaded FT ckpt {ckpt} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )
    else:
        print(f"[info] base only (pro_v1) load_from={load_from}")
    model.eval()
    return model


@torch.no_grad()
def infer_chunk(model, seq, ds, frame_ids: list, device: torch.device) -> list[dict]:
    from phenikaa_devkit.infer_batch_utils import collate_image_ego

    batches = [build_batch_from_frame(seq, ds, fid, device) for fid in frame_ids]
    batch = collate_image_ego(batches)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    traj = model.forward_infer(batch)  # B,T,3
    if device.type == "cuda":
        torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) * 1000.0 / len(frame_ids)
    rows = []
    for i, fid in enumerate(frame_ids):
        rows.append(
            {
                "frame_id": fid,
                "command": batch["commands"][i],
                "xy": traj[i, :, :2].float().cpu().numpy(),
                "latency_forward_ms": fwd_ms,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/media/server-03/8TB_03/11_11_2026_All_Sequences"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "fpd_base_eval_111111",
    )
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", type=Path, default=None)
    ap.add_argument("--max-sequences", type=int, default=0)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--min-frame-index", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument(
        "--match-pred-root",
        type=Path,
        default=ROOT / "outputs" / "prix_base_eval_111111",
        help="Reuse frame_ids from predictions_*.json under this root",
    )
    ap.add_argument(
        "--load-from",
        type=Path,
        default=FPD_ROOT / "checkpoints" / "release" / "pro_v1.pt",
    )
    ap.add_argument(
        "--backbone",
        type=Path,
        default=FPD_ROOT / "checkpoints" / "dinov2" / "model.safetensors",
    )
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="FT checkpoint (epoch_*.pth). Omit for base pro_v1 only.",
    )
    ap.add_argument("--fut-ts", type=int, default=10)
    ap.add_argument("--denoise-steps", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument(
        "--flat-seq",
        action="store_true",
        default=True,
        help="Save under <out>/<seq_id>/ (no DATASET_ date folder)",
    )
    ap.add_argument("--no-flat-seq", action="store_false", dest="flat_seq")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(
        load_from=args.load_from,
        backbone=args.backbone,
        ckpt=args.ckpt,
        fut_ts=args.fut_ts,
        denoise_steps=args.denoise_steps,
        device=device,
    )

    from phenikaa_devkit.dataset import PhenikaaDataset
    from phenikaa_devkit.infer_batch_utils import chunked, run_chunk_safe
    from phenikaa_devkit.split_io import load_match_frames, resolve_sequences

    bs = max(1, int(args.batch_size))
    ds = PhenikaaDataset(args.root)
    seqs = resolve_sequences(
        root=args.root,
        split=args.split,
        dataset=args.dataset,
        max_sequences=args.max_sequences,
    )

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[info] dataset={args.dataset} seqs={len(seqs)} device={device} "
        f"fut_ts={args.fut_ts} out={out_root} split={args.split}"
    )

    total_ok = total_err = 0
    fwd_ms_all: list[float] = []
    t_run = time.perf_counter()

    for si, seq in enumerate(seqs, 1):
        frames = seq.frame_ids("lidar")
        use = load_match_frames(args.match_pred_root, seq.dataset, seq.sequence_id)
        if use is None:
            use = frames[args.min_frame_index :: args.stride]
            if args.max_frames > 0:
                use = use[: args.max_frames]

        from phenikaa_devkit.pred_io import (
            pred_out_dir,
            save_frame_npy,
            save_predictions_json,
        )

        tag = "fpd_drive"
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
            return infer_chunk(model, seq, ds, fids, device)

        for chunk in chunked(use, bs):
            for fid, row, exc in run_chunk_safe(_run, chunk, tag=seq.sequence_id):
                if exc is not None:
                    total_err += 1
                    print(f"[err] {seq.sequence_id}/{fid}: {exc}")
                    continue
                xy = row.pop("xy")
                results.append(
                    {
                        "frame_id": fid,
                        "command": row["command"],
                        "trajectory_xy_m": xy.tolist(),
                        "latency_forward_ms": row["latency_forward_ms"],
                    }
                )
                save_frame_npy(out_dir, frame_id=fid, tag=tag, traj_xy=xy)
                fwd_ms_all.append(row["latency_forward_ms"])
                total_ok += 1

        save_predictions_json(out_dir, tag=tag, results=results)

    summary = {
        "model": "fpd_drive",
        "dataset": args.dataset,
        "n_ok": total_ok,
        "n_err": total_err,
        "batch_size": bs,
        "fut_ts": args.fut_ts,
        "load_from": str(args.load_from),
        "ckpt": str(args.ckpt) if args.ckpt else None,
        "out": str(out_root),
        "wall_s": time.perf_counter() - t_run,
        "forward_avg_ms": float(np.mean(fwd_ms_all)) if fwd_ms_all else None,
        "device": str(device),
    }
    sp = out_root / "run_summary_fpd_drive.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[wrote] {sp}")


if __name__ == "__main__":
    main()
