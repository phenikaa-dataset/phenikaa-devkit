#!/usr/bin/env bash
# Evaluate 12 curated scenarios for FT methods only.
set -eo pipefail
ROOT="/media/server-03/8TB_03/PHENIKAA DATASET"
cd "$ROOT"
source /home/server-03/miniconda3/etc/profile.d/conda.sh
conda activate OPC
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

exec python -m phenikaa_devkit.eval_scenario_12_ft \
  --out "$ROOT/outputs/scenario_12_ft" \
  --batch-size 8 \
  --workers 12 \
  "$@"
