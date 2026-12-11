#!/usr/bin/env python3
"""Run TinyVAD or SSR on Phenikaa All_Sequences (6 pinhole).

Saves flat under:
  <out>/<DATASET>/<seq>/predictions_<model>.json
  <out>/<DATASET>/<seq>/{frame}_traj_xy_<model>.npy

Examples:
  conda activate vad
  cd VAD && PYTHONPATH=..:.:$PYTHONPATH python -m phenikaa_devkit.run_vad_style_infer --model vad
  cd SSR && PYTHONPATH=..:.:$PYTHONPATH python -m phenikaa_devkit.run_vad_style_infer --model ssr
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
CALIB_DEFAULT = Path(
    "/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit/calib information"
)


def _model_paths(model: str) -> tuple[Path, Path, Path, str]:
    if model == "vad":
        repo = ROOT / "methods" / "TinyVAD"
        cfg = repo / "projects/configs/VAD/VAD_tiny_stage_2.py"
        ckpt = repo / "ckpts/VAD_tiny.pth"
        tag = "vad_tiny"
    elif model == "ssr":
        repo = ROOT / "SSR"
        cfg = repo / "projects/configs/SSR/SSR_e2e.py"
        ckpt = repo / "ckpts/ssr.pth"
        tag = "ssr"
    else:
        raise ValueError(model)
    return repo, cfg, ckpt, tag


def _mmcv_ext_available() -> bool:
    try:
        from mmcv.utils import ext_loader

        ext = ext_loader.load_ext("_ext", ["ms_deform_attn_forward"])
        # OPC mmcv-lite returns _ExtProxy / _MissingOp that only raises on call.
        if type(ext).__name__ in ("_ExtProxy", "ExtProxy"):
            return False
        op = getattr(ext, "ms_deform_attn_forward", None)
        if op is None or type(op).__name__ in ("_MissingOp", "MissingOp"):
            return False
        return True
    except Exception:
        return False


def _patch_msda_pytorch_fallback() -> None:
    """OPC ships mmcv-lite without CUDA MSDA — force PyTorch impl for infer."""
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch

    class _PyTorchMSDA(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            im2col_step,
        ):
            return multi_scale_deformable_attn_pytorch(
                value, value_spatial_shapes, sampling_locations, attention_weights
            )

        @staticmethod
        def backward(ctx, *grads):
            raise NotImplementedError("MSDA pytorch fallback is infer-only")

    mod_names = (
        "projects.mmdet3d_plugin.VAD.modules.multi_scale_deformable_attn_function",
        "projects.mmdet3d_plugin.VAD.modules.temporal_self_attention",
        "projects.mmdet3d_plugin.VAD.modules.spatial_cross_attention",
        "projects.mmdet3d_plugin.VAD.modules.decoder",
        "projects.mmdet3d_plugin.VAD.modules.encoder",
    )
    for name in mod_names:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        if hasattr(mod, "MultiScaleDeformableAttnFunction_fp32"):
            mod.MultiScaleDeformableAttnFunction_fp32 = _PyTorchMSDA
        if hasattr(mod, "MultiScaleDeformableAttnFunction_fp16"):
            mod.MultiScaleDeformableAttnFunction_fp16 = _PyTorchMSDA
    print("[info] MSDA: using PyTorch fallback (mmcv CUDA ext unavailable)")


def load_model(repo: Path, config_path: Path, ckpt_path: Path, device: torch.device):
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet.models import build_detector

    cfg = Config.fromfile(str(config_path))
    if cfg.get("plugin", False):
        importlib.import_module("projects.mmdet3d_plugin")
    if not _mmcv_ext_available():
        _patch_msda_pytorch_fallback()
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, str(ckpt_path), map_location="cpu")
    model.to(device).eval()
    # disable temporal for single-frame Phenikaa stride sampling
    if hasattr(model, "video_test_mode"):
        model.video_test_mode = False
    if hasattr(model, "prev_frame_info"):
        model.prev_frame_info = {
            "prev_bev": None,
            "scene_token": None,
            "prev_pos": 0,
            "prev_angle": 0,
        }
    return model, cfg


@torch.no_grad()
def infer_batch(
    model, samples: list[dict], device: torch.device, model_name: str
) -> list[dict]:
    from phenikaa_devkit.infer_batch_utils import collate_vad_samples

    def to_dev(x):
        return x.to(device) if torch.is_tensor(x) else x

    coll = collate_vad_samples(samples)
    img = to_dev(coll["img"])
    img_metas = coll["img_metas"]
    ego_his = to_dev(coll["ego_his_trajs"])
    ego_lcf = to_dev(coll["ego_lcf_feat"])

    img_feats = model.extract_feat(img=img, img_metas=img_metas)
    # TinyVAD head has no `cmd` kwarg — command is applied after ego_fut_preds.
    outs = model.pts_bbox_head(
        img_feats,
        img_metas,
        prev_bev=None,
        ego_his_trajs=ego_his,
        ego_lcf_feat=ego_lcf,
    )

    ego_fut = outs["ego_fut_preds"]
    if ego_fut.shape[0] != len(samples):
        raise RuntimeError(f"ego_fut_preds batch {ego_fut.shape[0]} != {len(samples)}")
    rows = []
    for b, sample in enumerate(samples):
        preds = ego_fut[b]  # [mode, fut_ts, 2] or already selected
        if preds.ndim == 3:
            cmd = int(sample["command"])
            cmd = min(cmd, preds.shape[0] - 1)
            plan = preds[cmd].cumsum(dim=-2)
        else:
            plan = preds.cumsum(dim=-2)
        plan = plan.detach().float().cpu().numpy()
        rows.append(
            {
                "frame_id": sample["frame_id"],
                "command": int(sample["command"]),
                "trajectory_xy_m": plan.astype(np.float32).tolist(),
                "model": model_name,
                "image_hw": list(sample["image_hw"]),
            }
        )
    return rows


def infer_one(model, sample: dict, device: torch.device, model_name: str) -> dict:
    return infer_batch(model, [sample], device, model_name)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("vad", "ssr"), required=True)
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
        default=ROOT / "outputs" / "ssr_eval",
    )
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", type=Path, default=None)
    ap.add_argument("--max-sequences", type=int, default=0)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--min-frame-index", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument("--match-pred-root", type=Path, default=None)
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config override (e.g. VAD_tiny_phenikaa_ft.py)",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint override (e.g. FT epoch_12.pth)",
    )
    ap.add_argument(
        "--tag",
        default=None,
        help="Output tag / predictions_<tag>.json (default from model)",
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

    sys.path.insert(0, str(ROOT))
    from phenikaa_devkit.dataset import PhenikaaDataset
    from phenikaa_devkit.infer_batch_utils import chunked, run_chunk_safe
    from phenikaa_devkit.split_io import load_match_frames, resolve_sequences
    from phenikaa_devkit.vad_style_adapter import build_sample

    repo, cfg_path, ckpt_path, tag = _model_paths(args.model)
    if args.config is not None:
        cfg_path = Path(args.config)
    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
    if args.tag:
        tag = str(args.tag)
    device = torch.device(args.device)
    print(f"[info] model={args.model} repo={repo}")
    print(f"[info] config={cfg_path}")
    print(f"[info] checkpoint={ckpt_path}")
    print(f"[info] tag={tag}")
    model, cfg = load_model(repo, cfg_path, ckpt_path, device)
    print(f"[info] device={device}")

    ds = PhenikaaDataset(args.root, calib_dir=args.calib)
    seqs = resolve_sequences(
        root=args.root,
        split=args.split,
        dataset=args.dataset,
        max_sequences=args.max_sequences,
        calib_dir=args.calib,
    )
    print(f"[info] sequences={len(seqs)} stride={args.stride} split={args.split}")

    out_root = args.out  # flat: <out>/<DATASET>/<seq>/
    out_root.mkdir(parents=True, exist_ok=True)

    all_lat_ms: list[float] = []
    fwd_lat_ms: list[float] = []
    total_ok = total_err = 0
    run_t0 = time.perf_counter()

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
        # reset temporal state per sequence
        if hasattr(model, "prev_frame_info"):
            model.prev_frame_info = {
                "prev_bev": None,
                "scene_token": None,
                "prev_pos": 0,
                "prev_angle": 0,
            }
        print(f"[seq {si}/{len(seqs)}] {seq.sequence_id} frames={len(use)}")
        print(f"[info] batch_size={bs}")

        def _run(fids, seq=seq):
            t0 = time.perf_counter()
            samples = [build_sample(ds, seq, f) for f in fids]
            t1 = time.perf_counter()
            preds = infer_batch(model, samples, device, tag)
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
                results.append(pred)
                total_ok += 1
                save_frame_npy(
                    out_dir, frame_id=fid, tag=tag, traj_xy=pred["trajectory_xy_m"]
                )
                print(
                    f"[ok] {fid} cmd={pred['command']} "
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
    summary_path = out_root / (args.dataset or "ALL") / f"run_summary_{tag}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    print("[summary]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
