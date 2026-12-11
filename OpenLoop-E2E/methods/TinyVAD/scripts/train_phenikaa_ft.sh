#!/usr/bin/env bash
# Fine-tune TinyVAD on Phenikaa — 12 epochs, batch=8, 6 cams, past2s/fut5s @ 2Hz.
# Auto-converts shared infos → vad_infos if missing.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VAD_ROOT="$ROOT/VAD"
cd "$ROOT"

if [[ -f /home/server-03/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /home/server-03/miniconda3/etc/profile.d/conda.sh
  if conda env list | grep -qE '^vad\s'; then
    conda activate vad
  elif conda env list | grep -qE '^OPC\s'; then
    conda activate OPC
  fi
fi

export PYTHONPATH="$ROOT:$VAD_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENCV_NUM_THREADS=1
export PYTHONUNBUFFERED=1

OUT="$ROOT/outputs/phenikaa_ft_p2f5_2hz"
WORK="$OUT/vad_tiny_ft_12e"
mkdir -p "$WORK"

echo "[hw] GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi -L || true

python -m phenikaa_devkit.train_vad_ft \
  --epochs 12 \
  --batch-size 4 \
  --workers 4 \
  --gpus 1 \
  --sd-info-dir "$OUT/infos" \
  --info-dir "$OUT/vad_infos" \
  --work-dir "$WORK" \
  --load-from "$VAD_ROOT/ckpts/VAD_tiny.pth" \
  --no-validate \
  "$@" \
  2>&1 | tee -a "$WORK/train.log"
