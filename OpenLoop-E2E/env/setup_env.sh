#!/usr/bin/env bash
# Recreate / activate the OpenLoop-E2E conda environment (OPC).
#
# Preferred (this machine already has OPC):
#   source env/setup_env.sh
#
# Fresh machine from export:
#   conda env create -f env/environment.yml
#   # or (exact package URLs): conda create --name OPC --file env/conda-explicit.txt
#   conda activate OPC
#   pip install -r env/requirements.txt   # only if needed for pip-only packages
set -eo pipefail

ENV_DIR="$(cd "$(dirname "$0")" && pwd)"
OPENLOOP_ROOT="$(cd "$ENV_DIR/.." && pwd)"

if [[ -f /home/server-03/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /home/server-03/miniconda3/etc/profile.d/conda.sh
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  echo "conda.sh not found; install Miniconda first." >&2
  exit 1
fi

ENV_NAME="${OPENLOOP_CONDA_ENV:-OPC}"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda activate "$ENV_NAME"
  echo "[env] activated existing conda env: $ENV_NAME"
else
  echo "[env] creating $ENV_NAME from environment.yml ..."
  conda env create -n "$ENV_NAME" -f "$ENV_DIR/environment.yml"
  conda activate "$ENV_NAME"
fi

export PYTHONPATH="$OPENLOOP_ROOT:$OPENLOOP_ROOT/methods/SparseDrive:$OPENLOOP_ROOT/methods/DiffusionDrive:$OPENLOOP_ROOT/methods/TinyVAD:$OPENLOOP_ROOT/methods/FPD-Drive:$OPENLOOP_ROOT/methods/DrivoR:${PYTHONPATH:-}"
python - <<'PY'
import sys, torch
print(f"[env] python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.is_available()}")
PY
echo "[env] see $ENV_DIR/versions.txt for the export snapshot"
