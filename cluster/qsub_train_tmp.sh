#!/usr/bin/env bash
set -euo pipefail

# PBS compute-node job: stage code and expand the dataset in node-local /tmp.
# TRAIN_CMD can refer to the extracted dataset through $DATASET_ROOT.
submit_dir="${PBS_O_WORKDIR:-$PWD}"
project_name="$(basename "$submit_dir")"
user_name="${USER:-$(id -un)}"
tmp_work_base="${TMP_WORK_BASE:-/tmp/${user_name}_work}"
job_tag="${PBS_JOBID:-manual_$(date +%Y%m%d_%H%M%S)}"
safe_job_tag="${job_tag//[^[:alnum:]_.-]/_}"
workdir="${tmp_work_base}/${project_name}_${safe_job_tag}"
repo_stage_dir="$workdir/repo"
dataset_root="$workdir/dataset"
archive_path="${ARCHIVE_PATH:-$submit_dir/archive.zip}"
result_dir="$submit_dir/runs/qsub_${safe_job_tag}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/python/bin/python3.13}"
export PYTHON_BIN

if [[ ! -r "$archive_path" ]]; then
  echo "[ERROR] archive is not readable: $archive_path" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[ERROR] Python is not executable: $PYTHON_BIN" >&2
  exit 2
fi

mkdir -p "$repo_stage_dir" "$dataset_root"

echo "[INFO] submit dir  : $submit_dir"
echo "[INFO] stage dir   : $repo_stage_dir"
echo "[INFO] archive     : $archive_path"
echo "[INFO] dataset root: $dataset_root"
echo "[INFO] result dir  : $result_dir"

copy_repo() {
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete \
      --exclude ".git/" \
      --exclude "__pycache__/" \
      --exclude "archive.zip" \
      --exclude "runs/" \
      "$submit_dir/" "$repo_stage_dir/"
  else
    (cd "$submit_dir" && tar \
      --exclude="./.git" \
      --exclude="./__pycache__" \
      --exclude="./archive.zip" \
      --exclude="./runs" \
      -cf - .) | (cd "$repo_stage_dir" && tar -xf -)
  fi
}

sync_runs_back() {
  if [[ ! -d "$repo_stage_dir/runs" ]]; then
    echo "[WARN] no runs directory was produced in the staged repository"
    return 0
  fi

  mkdir -p "$result_dir"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$repo_stage_dir/runs/" "$result_dir/"
  else
    cp -a "$repo_stage_dir/runs/." "$result_dir/"
  fi
  echo "[INFO] synced runs -> $result_dir"
}

cleanup() {
  local status="$1"
  trap - EXIT INT TERM
  sync_runs_back || echo "[WARN] failed to sync some training results" >&2
  if [[ "${KEEP_TMP:-0}" == "1" ]]; then
    echo "[INFO] KEEP_TMP=1; staged files remain at: $workdir"
  else
    rm -rf -- "$workdir"
    echo "[INFO] removed staged directory: $workdir"
  fi
  exit "$status"
}
trap 'cleanup $?' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[INFO] staging repository"
copy_repo

echo "[INFO] testing archive"
"$PYTHON_BIN" -m zipfile -t "$archive_path"
echo "[INFO] expanding archive"
"$PYTHON_BIN" -m zipfile -e "$archive_path" "$dataset_root"

cd "$repo_stage_dir"

export DATASET_ROOT="$dataset_root"
export TMPDIR="$workdir/tmp"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export TORCH_HOME="$TMPDIR/torch-cache"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$MPLCONFIGDIR"

if [[ "${INSTALL_DEPS:-0}" == "1" ]]; then
  echo "[INFO] installing Python dependencies into the current environment"
  "$PYTHON_BIN" -m pip install -r requirements.txt --no-cache-dir
fi

if [[ -z "${TRAIN_CMD:-}" ]]; then
  echo "[ERROR] TRAIN_CMD is empty" >&2
  echo '[ERROR] DATASET_ROOT is available to the command as $DATASET_ROOT' >&2
  exit 2
fi

echo "[INFO] train command: $TRAIN_CMD"
bash -lc "$TRAIN_CMD"
