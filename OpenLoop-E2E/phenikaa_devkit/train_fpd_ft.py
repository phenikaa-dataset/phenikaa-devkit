#!/usr/bin/env python3
"""Fine-tune FPD-Drive (pro_v1) on Phenikaa — same split/protocol as DiffusionDrive FT.

Freeze: DINOv2 image backbone
Train:  planner + refiner + scorer
Data:   outputs/phenikaa_ft_p2f5_2hz/infos (train/val/test)
Cameras: 4 (f0/l0/r0/b0 = CAM_P_F/FL/FR/B), matching pretrained pro_v1
Protocol: past 2s ego_his (4 wp) / future 5s @ 2Hz (fut_ts=10), 12 epochs
Loss:   L1 traj + scorer CE + soft collision  (ADE/FDE/collision focus)

Example:
  conda activate OPC
  cd "/media/server-03/8TB_03/PHENIKAA DATASET"
  export PYTHONPATH="$PWD:$PWD/methods/FPD-Drive:$PYTHONPATH"
  python -m phenikaa_devkit.train_fpd_ft \\
    --epochs 12 --batch-size 8 --workers 8 \\
    --load-from FPD-Drive/checkpoints/release/pro_v1.pt
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
FPD_ROOT = ROOT / "methods" / "FPD-Drive"
DEFAULT_INFO = ROOT / "outputs" / "phenikaa_ft_p2f5_2hz" / "infos"
DEFAULT_WORK = ROOT / "outputs" / "phenikaa_ft_p2f5_2hz" / "fpd_pro_v1_ft_12e"
DEFAULT_CKPT = FPD_ROOT / "checkpoints" / "release" / "pro_v1.pt"
DEFAULT_BACKBONE = FPD_ROOT / "checkpoints" / "dinov2" / "model.safetensors"


def _setup_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENCV_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    torch.set_num_threads(1)


def train(args: argparse.Namespace) -> None:
    _setup_env()
    import sys

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(FPD_ROOT))

    from phenikaa_devkit.fpd_phenikaa_data import PhenikaaFPDDataset, collate_fpd
    from phenikaa_devkit.fpd_phenikaa_model import (
        PhenikaaFPD,
        build_phenikaa_cfg,
        load_fpd_checkpoint,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and args.gpus > 0 else "cpu")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "train.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {msg}"
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    train_pkl = Path(args.info_dir) / "phenikaa_infos_train.pkl"
    if not train_pkl.is_file():
        raise FileNotFoundError(f"missing {train_pkl} (same infos as DiffusionDrive)")

    ds = PhenikaaFPDDataset(train_pkl, fut_ts=args.fut_ts)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fpd,
        persistent_workers=args.workers > 0,
    )
    iters_per_epoch = len(loader)
    max_iters = iters_per_epoch * args.epochs
    log(
        f"[cfg] n_train={len(ds)} batch={args.batch_size} workers={args.workers} "
        f"epochs={args.epochs} fut_ts={args.fut_ts} @2Hz cams=6 → iters={max_iters}"
    )

    cfg = build_phenikaa_cfg(
        checkpoint=args.load_from,
        backbone_weights=args.backbone,
        fut_ts=args.fut_ts,
        denoise_steps=args.denoise_steps,
        num_cams=6,
    )
    model = PhenikaaFPD(cfg).to(device)
    load_fpd_checkpoint(model, args.load_from, src_poses=8, dst_poses=args.fut_ts)
    model.freeze_backbone()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")

    global_step = 0
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        global_step = int(ckpt.get("step", 0))
        log(f"[resume] {args.resume_from} step={global_step}")

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=max_iters, eta_min=args.lr * 1e-3, last_epoch=global_step - 1
    )

    log(
        f"Start running FPD Phenikaa FT | work_dir={work_dir} | device={device} | "
        f"log_interval={args.log_interval}"
    )
    t0 = time.time()
    meter: dict[str, float] = defaultdict(float)
    meter_n = 0

    for epoch in range(args.epochs):
        if global_step >= max_iters:
            break
        for batch in loader:
            if global_step >= max_iters:
                break
            for k in (
                "image",
                "ego_status",
                "ego_his",
                "gt_traj",
                "gt_mask",
                "agent_boxes",
                "agent_mask",
            ):
                if k in batch and batch[k] is not None:
                    batch[k] = batch[k].to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            with autocast(enabled=args.amp and device.type == "cuda", dtype=torch.bfloat16):
                out = model.forward_train(batch)
                loss = out["loss"]
            if not torch.isfinite(loss):
                log(f"[warn] non-finite loss at step {global_step}; skip")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optim)
            scaler.update()
            sched.step()

            global_step += 1
            meter["loss"] += float(loss.detach())
            meter["loss_reg"] += float(out["loss_reg"])
            meter["loss_cls"] += float(out["loss_cls"])
            meter["loss_col"] += float(out["loss_col"])
            meter_n += 1

            if global_step % args.log_interval == 0:
                dt = (time.time() - t0) / max(1, args.log_interval)
                remain = max_iters - global_step
                eta_s = remain * dt
                eta = time.strftime("%H:%M:%S", time.gmtime(eta_s))
                lr = optim.param_groups[0]["lr"]
                log(
                    f"Iter [{global_step}/{max_iters}]\tlr: {lr:.3e}, "
                    f"eta: {eta}, time: {dt:.3f}, "
                    f"loss: {meter['loss']/meter_n:.4f}, "
                    f"loss_reg: {meter['loss_reg']/meter_n:.4f}, "
                    f"loss_cls: {meter['loss_cls']/meter_n:.4f}, "
                    f"loss_col: {meter['loss_col']/meter_n:.4f}"
                )
                meter.clear()
                meter_n = 0
                t0 = time.time()

            if global_step % iters_per_epoch == 0:
                ep = global_step // iters_per_epoch
                ckpt_path = work_dir / f"epoch_{ep}.pth"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optim": optim.state_dict(),
                        "step": global_step,
                        "epoch": ep,
                        "fut_ts": args.fut_ts,
                        "cfg_checkpoint": str(args.load_from),
                    },
                    ckpt_path,
                )
                latest = work_dir / "latest.pth"
                latest.write_bytes(ckpt_path.read_bytes())
                log(f"[ckpt] saved {ckpt_path}")

    meta = {
        "n_train": len(ds),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "max_iters": max_iters,
        "fut_ts": args.fut_ts,
        "cams": 6,
        "protocol": "past4s / future5s @ 2Hz",
        "load_from": str(args.load_from),
        "work_dir": str(work_dir),
    }
    (work_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"[done] {json.dumps(meta)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="FPD-Drive Phenikaa FT (ADE/FDE/collision)")
    ap.add_argument("--info-dir", type=Path, default=DEFAULT_INFO)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--load-from", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    ap.add_argument("--resume-from", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)  # same as DiffusionDrive FT
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=35.0)
    ap.add_argument("--fut-ts", type=int, default=10, help="5s @ 2Hz")
    ap.add_argument("--denoise-steps", type=int, default=4, help="DDIM steps during FT")
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", action="store_false", dest="amp")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
