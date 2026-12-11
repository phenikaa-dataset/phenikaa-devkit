#!/usr/bin/env bash
# Full Test split (600 sequences) open-loop benchmark, p2f5 @ 2Hz.
# Smoke: bash scripts/eval_test.sh --max-sequences 2
set -eo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/_env.sh"

OUT="${OPENLOOP_ROOT}/outputs/benchmark_test_p2f5_2hz_flat"
mkdir -p "$OUT"

python -m phenikaa_devkit.eval_benchmark_test_all \
  --data-root "$OPENLOOP_DATA" \
  --calib "$OPENLOOP_CALIB" \
  --split "$OPENLOOP_SPLIT/Test.txt" \
  --out "$OUT" \
  --stride 5 \
  --min-frame-index 20 \
  --max-frames 27 \
  --methods all \
  "$@"

echo "[test] done -> $OUT/summary_table.md"
