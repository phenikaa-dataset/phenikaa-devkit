#!/usr/bin/env bash
# Fine-tune DiffusionDrive planning on Phenikaa — 12 epochs.
# Protocol: past 2s / future 5s @ 2Hz. Reuses phenikaa_ft_p2f5_2hz/infos.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DD_ROOT="$ROOT/DiffusionDrive"
cd "$DD_ROOT"

if [[ -f /home/server-03/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /home/server-03/miniconda3/etc/profile.d/conda.sh
  if conda env list | grep -qE '^OPC\s'; then
    conda activate OPC
  elif conda env list | grep -qE '^sparsedrive\s'; then
    conda activate sparsedrive
  fi
fi

export PYTHONPATH="$ROOT:$DD_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENCV_NUM_THREADS=4
export PYTHONUNBUFFERED=1

NCPU="$(nproc)"
WORKERS=$((NCPU > 2 ? NCPU - 2 : NCPU))

CKPT="$DD_ROOT/ckpt/diffusiondrive_nusc_stage2.pth"
if [[ ! -f "$CKPT" ]]; then
  CKPT="$ROOT/DiffusionDrive/ckpt/diffusiondrive_nusc_stage2.pth"
fi

INFO_DIR="$ROOT/outputs/phenikaa_ft_p2f5_2hz/infos"
WORK_DIR="$ROOT/outputs/phenikaa_ft_p2f5_2hz/diffusiondrive_stage2_ft_12e"

echo "[hw] CPUs=$NCPU workers=$WORKERS GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi -L || true
echo "[ckpt] $CKPT"
echo "[info] $INFO_DIR"
echo "[work] $WORK_DIR"

EXTRA=()
if [[ ! -f "$INFO_DIR/phenikaa_infos_train.pkl" ]]; then
  EXTRA+=(--build-infos)
fi

python -m phenikaa_devkit.train_diffusiondrive_ft \
  --epochs 12 \
  --batch-size 8 \
  --gpus 1 \
  --workers "$WORKERS" \
  --root /media/server-03/8TB_03/11_11_2026_All_Sequences \
  --calib "$ROOT/Tutorials/Calib_Information" \
  --split-dir "$ROOT/outputs/seq_distribution/DATA_SPLIT" \
  --info-dir "$INFO_DIR" \
  --work-dir "$WORK_DIR" \
  --load-from "$CKPT" \
  "${EXTRA[@]}" \
  "$@"
