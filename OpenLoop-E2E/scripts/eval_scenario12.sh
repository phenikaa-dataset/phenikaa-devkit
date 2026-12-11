#!/usr/bin/env bash
# Curated 12-scenario open-loop eval (ADE / FDE / Collision) for FT methods.
set -eo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/_env.sh"

OUT="${OPENLOOP_ROOT}/outputs/scenario_12_ft"
mkdir -p "$OUT"

python -m phenikaa_devkit.eval_scenario_12_ft \
  --out "$OUT" \
  --batch-size 8 \
  --workers 12 \
  "$@"

echo "[scenario12] done -> $OUT/scenario_12_ft_results.txt"
