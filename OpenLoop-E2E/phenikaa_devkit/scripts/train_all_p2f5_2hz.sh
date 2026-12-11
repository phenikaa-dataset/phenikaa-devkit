#!/usr/bin/env bash
# Thin wrapper → repo scripts/train_all.sh (5 methods only).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec bash "$ROOT/scripts/train_all.sh" "$@"
