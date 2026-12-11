#!/usr/bin/env bash
# Common environment for OpenLoop-E2E (source this; do not execute).
# Works when sourced from bash or zsh.
#
#   source scripts/_env.sh

if [ -n "${BASH_SOURCE[0]:-}" ]; then
  _OPENLOOP_THIS="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  # shellcheck disable=SC2296
  _OPENLOOP_THIS="${(%):-%x}"
else
  _OPENLOOP_THIS="$0"
fi
_OPENLOOP_SCRIPTS="$(cd "$(dirname "$_OPENLOOP_THIS")" && pwd)"
export OPENLOOP_ROOT="$(cd "${_OPENLOOP_SCRIPTS}/.." && pwd)"

if [ ! -d "$OPENLOOP_ROOT/phenikaa_devkit" ]; then
  echo "Cannot find phenikaa_devkit under $OPENLOOP_ROOT" >&2
  return 1 2>/dev/null || exit 1
fi

# Local overrides (do NOT commit real data into the repo)
export OPENLOOP_DATA="${OPENLOOP_DATA:-/media/server-03/8TB_03/11_11_2026_All_Sequences}"
export OPENLOOP_CALIB="${OPENLOOP_CALIB:-$OPENLOOP_ROOT/Tutorials/Calib_Information}"
export OPENLOOP_SPLIT="${OPENLOOP_SPLIT:-${PHENIKAA_ROOT:-/media/server-03/8TB_03/PHENIKAA DATASET}/outputs/seq_distribution/DATA_SPLIT}"
export OPENLOOP_INFO="${OPENLOOP_INFO:-${PHENIKAA_ROOT:-/media/server-03/8TB_03/PHENIKAA DATASET}/outputs/phenikaa_ft_p2f5_2hz/infos}"
export OPENLOOP_MODELS="${OPENLOOP_MODELS:-$OPENLOOP_ROOT/models}"
export PHENIKAA_ROOT="${PHENIKAA_ROOT:-/media/server-03/8TB_03/PHENIKAA DATASET}"

if [ -f /home/server-03/miniconda3/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /home/server-03/miniconda3/etc/profile.d/conda.sh
  conda activate "${OPENLOOP_CONDA_ENV:-OPC}"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "${OPENLOOP_CONDA_ENV:-OPC}"
fi

export PYTHONPATH="$OPENLOOP_ROOT:$OPENLOOP_ROOT/methods/SparseDrive:$OPENLOOP_ROOT/methods/DiffusionDrive:$OPENLOOP_ROOT/methods/TinyVAD:$OPENLOOP_ROOT/methods/FPD-Drive:$OPENLOOP_ROOT/methods/DrivoR:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENCV_NUM_THREADS="${OPENCV_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$OPENLOOP_ROOT" || return 1
echo "[OpenLoop-E2E] ROOT=$OPENLOOP_ROOT"
echo "[OpenLoop-E2E] DATA=$OPENLOOP_DATA"
echo "[OpenLoop-E2E] MODELS=$OPENLOOP_MODELS  GPU=${CUDA_VISIBLE_DEVICES}"
