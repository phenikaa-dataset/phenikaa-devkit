#!/usr/bin/env bash
# Fine-tune SparseDrive planning on Phenikaa — 12 epochs.
# Protocol: past 2s / future 5s @ 2Hz (ego_his=4, ego_fut_ts=10), 6 cams, GT=SLAM.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SD_ROOT="$ROOT/SparseDrive"
cd "$SD_ROOT"

if [[ -f /home/server-03/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /home/server-03/miniconda3/etc/profile.d/conda.sh
  if conda env list | grep -qE '^OPC\s'; then
    conda activate OPC
  elif conda env list | grep -qE '^sparsedrive\s'; then
    conda activate sparsedrive
  fi
fi

export PYTHONPATH="$ROOT:$SD_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENCV_NUM_THREADS=4
export PYTHONUNBUFFERED=1

NCPU="$(nproc)"
WORKERS=$((NCPU > 2 ? NCPU - 2 : NCPU))

CKPT="$SD_ROOT/ckpt/sparsedrive_stage2.pth"
INFO_DIR="$ROOT/outputs/phenikaa_ft_p2f5_2hz/infos"
WORK_DIR="$ROOT/outputs/phenikaa_ft_p2f5_2hz/sparsedrive_stage2_ft_12e"

echo "[hw] CPUs=$NCPU workers=$WORKERS GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi -L || true
echo "[ckpt] $CKPT"
echo "[info] $INFO_DIR"
echo "[work] $WORK_DIR"

mkdir -p "$WORK_DIR"

EXTRA=()
if [[ ! -f "$INFO_DIR/phenikaa_infos_train.pkl" ]]; then
  EXTRA+=(--build-infos)
fi

python -m phenikaa_devkit.train_sparsedrive_ft \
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
