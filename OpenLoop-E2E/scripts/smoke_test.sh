#!/usr/bin/env bash
# Mini / smoke eval on the first N Test sequences (default 2).
# Example:
#   bash scripts/smoke_test.sh
#   bash scripts/smoke_test.sh 1 sparsedrive_ft,fpd_ft
set -eo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/_env.sh"

N="${1:-2}"
METHODS="${2:-sparsedrive_base,sparsedrive_ft,diffusiondrive_base,diffusiondrive_ft,vad_tiny_base,vad_tiny_ft,fpd_base,fpd_ft,drivor_base,drivor_ft}"
OUT="${OPENLOOP_ROOT}/outputs/openloop_smoke"

mkdir -p "$OUT"
echo "[smoke] max-sequences=$N methods=$METHODS out=$OUT"

python -m phenikaa_devkit.eval_benchmark_test_all \
  --data-root "$OPENLOOP_DATA" \
  --calib "$OPENLOOP_CALIB" \
  --split "$OPENLOOP_SPLIT/Test.txt" \
  --out "$OUT" \
  --stride 5 \
  --min-frame-index 20 \
  --max-frames 27 \
  --max-sequences "$N" \
  --batch-size 8 \
  --methods "$METHODS"

echo "[smoke] done -> $OUT/summary_table.md"
