#!/usr/bin/env python3
"""Fine-tune SparseDrive planning on Phenikaa (12 epochs).

Freeze: img_backbone, img_neck, det_head, map_head
Train:  motion_plan_head only
Load:   ckpt/sparsedrive_stage2.pth (strict=False for ego_fut_ts=10 @ 2Hz)
Protocol: past 2s / future 5s @ 2Hz (his=4, fut=10), 6 cams, GT=SLAM
Infos:  outputs/phenikaa_ft_p2f5_2hz/infos

Example:
  conda activate sparsedrive
  cd SparseDrive
  PYTHONPATH=..:.:$PYTHONPATH python -m phenikaa_devkit.train_sparsedrive_ft \\
      --gpus 1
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
SD_ROOT = ROOT / "methods" / "SparseDrive"
DEFAULT_CFG = SD_ROOT / "projects/configs/sparsedrive_small_stage2_phenikaa_ft.py"
DEFAULT_SPLIT = ROOT / "outputs/seq_distribution/DATA_SPLIT"
DEFAULT_INFO = ROOT / "outputs" / "phenikaa_ft_p2f5_2hz" / "infos"
DEFAULT_WORK = ROOT / "outputs" / "phenikaa_ft_p2f5_2hz" / "sparsedrive_stage2_ft_12e"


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
    env["PYTHONPATH"] = f"{ROOT}:{SD_ROOT}:{env.get('PYTHONPATH', '')}"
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


def train(args: argparse.Namespace) -> None:
    os.chdir(SD_ROOT)
    # Prefer SparseDrive/projects over SSR/VAD/DiffusionDrive on PYTHONPATH.
    for key in list(sys.modules):
        if key == "projects" or key.startswith("projects."):
            del sys.modules[key]
    drop_roots = {
        (ROOT / "SSR").resolve(),
        (ROOT / "methods" / "TinyVAD").resolve(),
        (ROOT / "methods" / "DiffusionDrive").resolve(),
        (ROOT / "methods" / "SparseDrive" / "SSR").resolve(),
        (ROOT / "methods" / "SparseDrive" / "DiffusionDrive").resolve(),
    }
    cleaned = []
    for p in sys.path:
        try:
            rp = Path(p).resolve()
        except Exception:
            cleaned.append(p)
            continue
        if rp in drop_roots or rp == SD_ROOT.resolve():
            continue
        cleaned.append(p)
    # SparseDrive first so `import projects` resolves to SparseDrive/projects.
    sys.path = [str(SD_ROOT), str(ROOT)] + cleaned

    # maximize CPU / GPU throughput knobs
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid oversubscribe with DataLoader
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_NUM_THREADS", "4")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataset
    from mmdet.models import build_detector
    from mmdet.utils import get_root_logger

    # NumPy>=1.24 removed np.int/np.float aliases used by older mmdet code.
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    if not hasattr(np, "bool"):
        np.bool = bool  # type: ignore[attr-defined]

    # Torch>=2.6 defaults weights_only=True; legacy/mmcv ckpts (resnet50 tar) need False.
    _torch_load = torch.load

    def _torch_load_compat(*a, **kw):
        kw.setdefault("weights_only", False)
        return _torch_load(*a, **kw)

    torch.load = _torch_load_compat  # type: ignore[assignment]
    print("[patch] numpy aliases + torch.load(weights_only=False)")

    plugin = importlib.import_module("projects.mmdet3d_plugin")
    print(f"[plugin] {plugin.__file__}")
    from projects.mmdet3d_plugin.apis.train import custom_train_model

    runtime_cfg = _patch_cfg_length(
        args.config, args.info_dir, args.batch_size, args.epochs
    )
    # Honor CLI --workers in runtime cfg (patch above uses cpu-derived default).
    if hasattr(args, "workers") and args.workers:
        import re as _re

        text = runtime_cfg.read_text()
        text = _re.sub(
            r"workers_per_gpu=\d+",
            f"workers_per_gpu={int(args.workers)}",
            text,
            count=1,
        )
        runtime_cfg.write_text(text)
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
            candidates = [
                Path(ckpt),
                SD_ROOT / ckpt,
                ROOT / ckpt,
                SD_ROOT / "ckpt" / Path(ckpt).name,
            ]
            ckpt_path = next((p for p in candidates if p.is_file()), None)
            if ckpt_path is None:
                raise FileNotFoundError(f"--load-from not found: {ckpt}")
            print(f"[load] {ckpt_path} (strict=False)")
            load_checkpoint(model, str(ckpt_path), map_location="cpu", strict=False)

    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)

    _freeze_modules(model)

    # mmcv-lite: force FocalLoss onto pure-PyTorch path (no CUDA _ext stub).
    # Without this, OPC torch+mmcv stub hits CUDA scatter assert in det_head.loss
    # (same patch as train_diffusiondrive_ft.py).
    import torch.nn.functional as F
    from mmdet.models.losses.focal_loss import FocalLoss, py_sigmoid_focal_loss

    def _focal_forward_py(
        self, pred, target, weight=None, avg_factor=None, reduction_override=None
    ):
        reduction = reduction_override if reduction_override else self.reduction
        if self.activated:
            from mmdet.models.losses.focal_loss import py_focal_loss_with_prob

            loss = py_focal_loss_with_prob(
                pred,
                target,
                weight,
                gamma=self.gamma,
                alpha=self.alpha,
                reduction=reduction,
                avg_factor=avg_factor,
            )
        else:
            if target.dim() == 1:
                num_classes = pred.size(-1)
                # background index == num_classes is valid for SparseDrive sampler
                target = F.one_hot(target.long().clamp(min=0), num_classes=num_classes + 1)[
                    :, :num_classes
                ]
            target = target.type_as(pred)
            loss = py_sigmoid_focal_loss(
                pred,
                target,
                weight,
                gamma=self.gamma,
                alpha=self.alpha,
                reduction=reduction,
                avg_factor=avg_factor,
            )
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
    logger.info(
        f"protocol=past4s/future5s@2Hz ego_fut_ts={cfg.get('ego_fut_ts', '?')} "
        f"plan_anchor={cfg.model.head.motion_plan_head.plan_anchor}"
    )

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
    ap.add_argument("--load-from", type=str, default="ckpt/sparsedrive_stage2.pth")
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

    def _abs(p: Path) -> Path:
        p = Path(p)
        if p.is_absolute():
            return p
        # Prefer paths relative to repo root (user cwd), then CWD.
        cand = (ROOT / p).resolve()
        if cand.exists() or (ROOT / p).exists():
            return cand
        return p.resolve()

    args.config = _abs(args.config)
    args.root = _abs(args.root)
    args.calib = _abs(args.calib)
    args.split_dir = _abs(args.split_dir)
    args.info_dir = _abs(args.info_dir)
    args.work_dir = _abs(args.work_dir)

    if args.build_infos or args.infos_only or not (args.info_dir / "phenikaa_infos_train.pkl").is_file():
        build_infos(args)
        if args.infos_only:
            return

    train(args)


if __name__ == "__main__":
    main()
