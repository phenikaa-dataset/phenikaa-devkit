#!/usr/bin/env python3
"""Fine-tune DiffusionDrive planning on Phenikaa (8 epochs).

Freeze: img_backbone, img_neck, det_head, map_head
Train:  motion_plan_head only
Load:   ckpt/diffusiondrive_nusc_stage2.pth (strict=False for ego_fut_ts=10 @ 2Hz)

Example:
  conda activate sparsedrive
  cd DiffusionDrive
  PYTHONPATH=..:.:$PYTHONPATH python -m phenikaa_devkit.train_diffusiondrive_ft \\
      --build-infos --gpus 1
"""

from __future__ import annotations

import argparse
import importlib
import os
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DD_ROOT = ROOT / "methods" / "DiffusionDrive"
DEFAULT_CFG = DD_ROOT / "projects/configs/diffusiondrive_configs/diffusiondrive_small_stage2_phenikaa_ft.py"
DEFAULT_SPLIT = ROOT / "outputs/seq_distribution/DATA_SPLIT"
DEFAULT_INFO = Path(
    "/media/server-03/8TB_03/PHENIKAA DATASET/outputs/phenikaa_ft_p2f5_2hz/infos"
)
DEFAULT_WORK = Path(
    "/media/server-03/8TB_03/PHENIKAA DATASET/outputs/phenikaa_ft_p2f5_2hz/diffusiondrive_stage2_ft_12e"
)


def _cpu_count() -> int:
    return int(os.cpu_count() or 8)


def build_infos(args: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        "-m",
        "phenikaa_devkit.build_sparsedrive_phenikaa_infos",
        "--root",
        str(args.root),
        "--calib",
        str(args.calib),
        "--split-dir",
        str(args.split_dir),
        "--out-dir",
        str(args.info_dir),
        "--workers",
        str(args.workers),
        "--past-s",
        "2",
        "--future-s",
        "5",
        "--traj-hz",
        "2",
        "--stride-s",
        "0.5",
    ]
    if args.max_sequences > 0:
        cmd.extend(["--max-sequences", str(args.max_sequences)])
    env = os.environ.copy()
    # Prefer DD over any leftover SparseDrive/VAD on the parent PYTHONPATH.
    env["PYTHONPATH"] = f"{DD_ROOT}:{ROOT}"
    print("[build-infos]", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def _patch_cfg_length(cfg_path: Path, info_dir: Path, batch_size: int, num_epochs: int) -> Path:
    """Write a runtime cfg with correct iters from train pkl length."""
    train_pkl = info_dir / "phenikaa_infos_train.pkl"
    with train_pkl.open("rb") as f:
        n = len(pickle.load(f)["infos"])
    text = cfg_path.read_text()
    # replace length + derived iters
    import re

    text = re.sub(
        r"length = \{[^}]+\}",
        f"length = {{'phenikaa': {n}}}",
        text,
        count=1,
    )
    text = re.sub(r"batch_size = \d+", f"batch_size = {batch_size}", text, count=1)
    text = re.sub(r"num_epochs = \d+", f"num_epochs = {num_epochs}", text, count=1)
    text = re.sub(
        r'anno_root = "[^"]*"',
        f'anno_root = "{str(info_dir).rstrip("/")}/"',
        text,
        count=1,
    )
    # workers
    workers = max(4, min(16, _cpu_count() - 2))
    text = re.sub(
        r"workers_per_gpu=\d+",
        f"workers_per_gpu={workers}",
        text,
        count=1,
    )
    out = cfg_path.with_name(cfg_path.stem + "_runtime.py")
    out.write_text(text)
    print(f"[cfg] n_train={n} batch={batch_size} epochs={num_epochs} workers={workers}")
    print(f"[cfg] wrote {out}")
    return out


def _freeze_modules(model) -> None:
    train_prefixes = ("head.motion_plan_head",)
    n_train = 0
    n_freeze = 0
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in train_prefixes):
            p.requires_grad = True
            n_train += p.numel()
        else:
            p.requires_grad = False
            n_freeze += p.numel()
    print(
        f"[freeze] trainable_params={n_train/1e6:.2f}M  "
        f"frozen_params={n_freeze/1e6:.2f}M  (motion_plan_head only)"
    )


def _ensure_diffusiondrive_plugin() -> None:
    """Load DiffusionDrive's projects.mmdet3d_plugin (not SparseDrive/VAD/...).

    Sibling repos also ship ``projects/mmdet3d_plugin``. If they appear earlier on
    PYTHONPATH (or ``projects`` already has an ``__init__.py`` while DD did not),
    ``import projects.mmdet3d_plugin`` silently binds SparseDrive → KeyError:
    ``V1SparseDrive is not in the models registry``.
    """
    conflict_markers = (
        "/SparseDrive",
        "/TinyVAD",
        "/PRIX",
        "/FPD-Drive",
        "/DrivoR",
        "/UniAD",
    )
    cleaned: list[str] = []
    for p in sys.path:
        if any(m in p.replace("\\", "/") for m in conflict_markers):
            continue
        cleaned.append(p)
    sys.path[:] = cleaned
    # DD first so ``projects`` resolves here (needs projects/__init__.py).
    for p in (str(ROOT), str(DD_ROOT)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    # Drop any wrong cached package from a prior import in this process.
    drop = [k for k in list(sys.modules) if k == "projects" or k.startswith("projects.")]
    for k in drop:
        del sys.modules[k]
    plug = importlib.import_module("projects.mmdet3d_plugin")
    plug_file = Path(getattr(plug, "__file__", "") or "")
    if "DiffusionDrive" not in str(plug_file):
        raise ImportError(
            f"Expected DiffusionDrive plugin, got: {plug_file}. "
            "Unset SparseDrive (and other repos with projects/) from PYTHONPATH, "
            'e.g. export PYTHONPATH="$PWD:$PWD/DiffusionDrive"'
        )
    from mmdet.models import DETECTORS

    if "V1SparseDrive" not in DETECTORS.module_dict:
        raise ImportError(
            "V1SparseDrive not registered after loading "
            f"{plug_file}. Check DiffusionDrive plugin imports."
        )
    print(f"[plugin] {plug_file} (V1SparseDrive OK)")


def train(args: argparse.Namespace) -> None:
    os.chdir(DD_ROOT)
    _ensure_diffusiondrive_plugin()

    # maximize CPU / GPU throughput knobs
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid oversubscribe with DataLoader
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_NUM_THREADS", "4")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    import numpy as np
    import torch

    # NumPy>=1.24 removed np.int/np.float aliases used by older mmdet code.
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    if not hasattr(np, "bool"):
        np.bool = bool  # type: ignore[attr-defined]

    # Torch>=2.6 defaults weights_only=True; legacy/mmcv ckpts need False.
    _torch_load = torch.load

    def _torch_load_compat(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _torch_load(*args, **kwargs)

    torch.load = _torch_load_compat  # type: ignore[assignment]

    from mmcv import Config
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataset
    from mmdet.models import build_detector
    from mmdet.utils import get_root_logger

    from projects.mmdet3d_plugin.apis.train import custom_train_model

    runtime_cfg = _patch_cfg_length(
        args.config, args.info_dir, args.batch_size, args.epochs
    )
    cfg = Config.fromfile(str(runtime_cfg))
    cfg.work_dir = str(args.work_dir)
    cfg.gpu_ids = list(range(args.gpus))
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.seed = args.seed
    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(phenikaa_ft=True, epochs=args.epochs)

    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    import time as _time

    timestamp = _time.strftime("%Y%m%d_%H%M%S", _time.localtime())
    log_file = str(Path(cfg.work_dir) / f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    set_random_seed(args.seed, deterministic=args.deterministic)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg.data.train.work_dir = cfg.work_dir
    if hasattr(cfg.data, "val") and cfg.data.val is not None:
        cfg.data.val.work_dir = cfg.work_dir

    datasets = [build_dataset(cfg.data.train)]
    model = build_detector(
        cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg")
    )
    model.init_weights()

    resume = args.resume_from or cfg.get("resume_from")
    if resume:
        rpath = Path(resume)
        if not rpath.is_file():
            rpath = Path(args.work_dir) / resume
        if not rpath.is_file():
            raise FileNotFoundError(f"--resume-from not found: {resume}")
        cfg.resume_from = str(rpath)
        cfg.load_from = None
        print(f"[resume] {rpath}")
    else:
        ckpt = args.load_from or cfg.get("load_from")
        if ckpt:
            ckpt_path = Path(ckpt)
            if not ckpt_path.is_file():
                ckpt_path = DD_ROOT / ckpt
            print(f"[load] {ckpt_path} (strict=False)")
            load_checkpoint(model, str(ckpt_path), map_location="cpu", strict=False)

    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)

    _freeze_modules(model)

    # mmcv-lite: force FocalLoss onto pure-PyTorch path (no CUDA _ext).
    import torch.nn.functional as F
    from mmdet.models.losses.focal_loss import FocalLoss, py_sigmoid_focal_loss

    def _focal_forward_py(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        reduction = reduction_override if reduction_override else self.reduction
        if self.activated:
            from mmdet.models.losses.focal_loss import py_focal_loss_with_prob
            loss = py_focal_loss_with_prob(
                pred, target, weight, gamma=self.gamma, alpha=self.alpha,
                reduction=reduction, avg_factor=avg_factor)
        else:
            if target.dim() == 1:
                num_classes = pred.size(-1)
                target = F.one_hot(target.long(), num_classes=num_classes + 1)[:, :num_classes]
            target = target.type_as(pred)
            loss = py_sigmoid_focal_loss(
                pred, target, weight, gamma=self.gamma, alpha=self.alpha,
                reduction=reduction, avg_factor=avg_factor)
        return self.loss_weight * loss

    FocalLoss.forward = _focal_forward_py  # type: ignore[method-assign]
    print("[patch] FocalLoss -> pure PyTorch")

    # Keep planning (+ agent-motion) losses; still run det.loss for sampler.indices.
    orig_loss = model.head.loss

    def planning_focus_loss(model_outs, data):
        losses = orig_loss(model_outs, data)
        out = {
            k: v
            for k, v in losses.items()
            if ("plan" in k.lower()) or k.startswith("motion_loss")
        }
        return out if out else losses

    model.head.loss = planning_focus_loss
    model.CLASSES = datasets[0].CLASSES

    logger.info(f"work_dir={cfg.work_dir}")
    logger.info(f"epochs={args.epochs} batch={args.batch_size} gpus={args.gpus}")
    logger.info(f"train_samples={len(datasets[0])}")

    custom_train_model(
        model,
        datasets,
        cfg,
        distributed=(args.gpus > 1),
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=dict(phenikaa=True),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/media/server-03/8TB_03/11_11_2026_All_Sequences"),
    )
    ap.add_argument(
        "--calib",
        type=Path,
        default=Path(
            "/media/server-03/8TB_03/PHENIKAA DATASET/Tutorials/Calib_Information"
        ),
    )
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--info-dir", type=Path, default=DEFAULT_INFO)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--load-from", type=str, default="ckpt/diffusiondrive_nusc_stage2.pth")
    ap.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Resume full trainer state from latest/*.pth (optimizer+iter). "
        "Prefer this over --load-from when continuing after stop.",
    )
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(4, _cpu_count() - 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--build-infos", action="store_true")
    ap.add_argument("--infos-only", action="store_true")
    ap.add_argument("--max-sequences", type=int, default=0, help="debug: limit seqs per split")
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()

    if args.build_infos or args.infos_only or not (args.info_dir / "phenikaa_infos_train.pkl").is_file():
        build_infos(args)
        if args.infos_only:
            return

    train(args)


if __name__ == "__main__":
    main()
