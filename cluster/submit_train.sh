#!/usr/bin/env bash
set -euo pipefail

# Submit cluster/qsub_train_tmp.sh to PBS.
#
# Example:
#   TRAIN_CMD='python my_train.py --dataset-root "$DATASET_ROOT"' \
#   QSUB_RESOURCE="-l select=1:ncpus=8:ngpus=1 -l walltime=24:00:00" \
#   ./cluster/submit_train.sh

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$script_dir/.." && pwd)"
job_script="$repo_dir/cluster/qsub_train_tmp.sh"

if [[ ! -f "$job_script" ]]; then
  echo "[ERROR] job script not found: $job_script" >&2
  exit 1
fi
if ! command -v qsub >/dev/null 2>&1; then
  echo "[ERROR] qsub was not found" >&2
  exit 1
fi

: "${TRAIN_CMD:?Set TRAIN_CMD to the command that starts training}"

QSUB_RESOURCE="${QSUB_RESOURCE:-}"
QSUB_QUEUE="${QSUB_QUEUE:-}"
KEEP_TMP="${KEEP_TMP:-0}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
TMP_WORK_BASE="${TMP_WORK_BASE:-/tmp/${USER:-$(id -un)}_work}"
ARCHIVE_PATH="${ARCHIVE_PATH:-$repo_dir/archive.zip}"

if [[ ! -r "$ARCHIVE_PATH" ]]; then
  echo "[ERROR] archive is not readable: $ARCHIVE_PATH" >&2
  exit 1
fi

qsub_args=()
if [[ -n "$QSUB_RESOURCE" ]]; then
  read -r -a resource_args <<< "$QSUB_RESOURCE"
  qsub_args+=("${resource_args[@]}")
fi
if [[ -n "$QSUB_QUEUE" ]]; then
  qsub_args+=("-q" "$QSUB_QUEUE")
fi

export TRAIN_CMD KEEP_TMP INSTALL_DEPS TMP_WORK_BASE ARCHIVE_PATH

echo "[INFO] repo        : $repo_dir"
echo "[INFO] job script  : $job_script"
echo "[INFO] archive     : $ARCHIVE_PATH"
echo "[INFO] tmp base    : $TMP_WORK_BASE"
echo "[INFO] keep tmp    : $KEEP_TMP"
echo "[INFO] install deps: $INSTALL_DEPS"
echo "[INFO] train cmd   : $TRAIN_CMD"

cd "$repo_dir"
qsub "${qsub_args[@]}" \
  -v TRAIN_CMD,KEEP_TMP,INSTALL_DEPS,TMP_WORK_BASE,ARCHIVE_PATH \
  "$job_script"
