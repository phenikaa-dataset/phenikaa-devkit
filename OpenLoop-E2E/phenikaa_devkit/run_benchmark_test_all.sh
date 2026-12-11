#!/usr/bin/env bash
# Full Test-set benchmark (600 seq) — p2f5 @ 2Hz (same as Phenikaa FT training)
#
# Methods (default): SparseDrive / DiffusionDrive / FPD-Drive / DrivoR / PRIX / TinyVAD
#                    × {original base, FT 12e}
# Metrics: ADE / FDE / Collision  → one folder
# Layout: flat <out>/preds/<method>/<seq_id>/{frame}_traj_xy_*.npy  (no DATASET_ date)
#
# Usage:
#   bash phenikaa_devkit/run_benchmark_test_all.sh
#   bash phenikaa_devkit/run_benchmark_test_all.sh --max-sequences 2
#   bash phenikaa_devkit/run_benchmark_test_all.sh --methods drivor_base,drivor_ft
#   bash phenikaa_devkit/run_benchmark_test_all.sh --score-only
#   bash phenikaa_devkit/run_benchmark_test_all.sh --batch-size 1   # default is 8
#
# Or pure Python:
#   python -m phenikaa_devkit.eval_benchmark_test_all --methods all

set -eo pipefail
ROOT="/media/server-03/8TB_03/PHENIKAA DATASET"
cd "$ROOT"

# conda activate/deactivate scripts touch unbound vars; keep -u off until after.
source /home/server-03/miniconda3/etc/profile.d/conda.sh
conda activate OPC
set -u

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OUT="$ROOT/outputs/benchmark_test_p2f5_2hz_flat"
SPLIT="$ROOT/outputs/seq_distribution/DATA_SPLIT/Test.txt"
DATA="/media/server-03/8TB_03/11_11_2026_All_Sequences"
CALIB="$ROOT/Tutorials/Calib_Information"

mkdir -p "$OUT"

echo "[run] =============================================="
echo "[run] Phenikaa Test eval (past2s / future5s @ 2Hz, t0 in [2s,15s])"
echo "[run] out=$OUT"
echo "[run] split=$SPLIT  (expect 600 seq)"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[run] extra args: $*"
echo "[run] =============================================="

python -m phenikaa_devkit.eval_benchmark_test_all \
  --data-root "$DATA" \
  --calib "$CALIB" \
  --split "$SPLIT" \
  --out "$OUT" \
  --stride 5 \
  --min-frame-index 20 \
  --max-frames 27 \
  --methods all \
  "$@"

echo "[run] done. See:"
echo "  $OUT/summary_table.md"
echo "  $OUT/summary_table.json"
echo "  $OUT/run.log"
