#!/usr/bin/env bash
# Fine-tune all 5 methods (past 2s / future 5s @ 2Hz, 12 epochs).
# Skip: SKIP_BUILD=1 SKIP_SD=1 SKIP_DD=1 SKIP_VAD=1 SKIP_FPD=1 SKIP_DRIVOR=1
set -eo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/_env.sh"

OUT="${OPENLOOP_ROOT}/outputs/phenikaa_ft_p2f5_2hz"
INFO="${OPENLOOP_INFO}"
mkdir -p "$OUT"

NCPU="$(nproc)"
WORKERS=$((NCPU > 2 ? NCPU - 2 : NCPU))
if (( WORKERS > 8 )); then WORKERS=8; fi

SD_BASE="${OPENLOOP_MODELS}/SparseDrive/base.pth"
DD_BASE="${OPENLOOP_MODELS}/DiffusionDrive/base.pth"
VAD_BASE="${OPENLOOP_MODELS}/TinyVAD/base.pth"
FPD_BASE="${OPENLOOP_MODELS}/FPD-Drive/base.pt"
DRV_BASE="${OPENLOOP_MODELS}/DrivoR/base.pth"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo "===== BUILD INFOS past=2s fut=5s @2Hz ====="
  python -m phenikaa_devkit.build_sparsedrive_phenikaa_infos \
    --root "$OPENLOOP_DATA" \
    --calib "$OPENLOOP_CALIB" \
    --split-dir "$OPENLOOP_SPLIT" \
    --out-dir "$INFO" \
    --past-s 2 --future-s 5 --traj-hz 2 --stride-s 0.5
fi

if [[ "${SKIP_SD:-0}" != "1" ]]; then
  echo "===== SparseDrive FT 12e ====="
  python -m phenikaa_devkit.train_sparsedrive_ft \
    --epochs 12 --batch-size 8 --workers "$WORKERS" --gpus 1 \
    --info-dir "$INFO" \
    --work-dir "$OUT/sparsedrive_stage2_ft_12e" \
    --load-from "$SD_BASE"
fi

if [[ "${SKIP_DD:-0}" != "1" ]]; then
  echo "===== DiffusionDrive FT 12e ====="
  python -m phenikaa_devkit.train_diffusiondrive_ft \
    --epochs 12 --batch-size 8 --workers "$WORKERS" --gpus 1 \
    --info-dir "$INFO" \
    --work-dir "$OUT/diffusiondrive_stage2_ft_12e" \
    --load-from "$DD_BASE"
fi

if [[ "${SKIP_VAD:-0}" != "1" ]]; then
  echo "===== TinyVAD FT 12e ====="
  python -m phenikaa_devkit.train_vad_ft \
    --epochs 12 --batch-size 8 --workers "$WORKERS" --gpus 1 \
    --sd-info-dir "$INFO" \
    --info-dir "$OUT/vad_infos" \
    --work-dir "$OUT/vad_tiny_ft_12e" \
    --load-from "$VAD_BASE" \
    --no-validate
fi

if [[ "${SKIP_FPD:-0}" != "1" ]]; then
  echo "===== FPD-Drive FT 12e ====="
  python -m phenikaa_devkit.train_fpd_ft \
    --epochs 12 --batch-size 8 --workers "$WORKERS" \
    --info-dir "$INFO" \
    --work-dir "$OUT/fpd_pro_v1_ft_12e" \
    --load-from "$FPD_BASE"
fi

if [[ "${SKIP_DRIVOR:-0}" != "1" ]]; then
  echo "===== DrivoR FT 12e ====="
  python -m phenikaa_devkit.train_drivor_ft \
    --epochs 12 --batch-size 8 --workers "$WORKERS" \
    --info-dir "$INFO" \
    --work-dir "$OUT/drivor_nav1_ft_12e_6cam" \
    --load-from "$DRV_BASE"
fi

echo "[train_all] done. Checkpoints under $OUT"
