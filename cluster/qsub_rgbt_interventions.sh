#!/usr/bin/env bash
# PBS direct job: qsub cluster/qsub_rgbt_interventions.sh
#PBS -N rgbt_interventions
#PBS -j oe
#PBS -l select=1:ncpus=8:ngpus=1
#PBS -l walltime=06:00:00

set -euo pipefail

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
result_dir="$submit_dir/runs/rgbt_interventions/${safe_job_tag}"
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

runtime_lib="$TMPDIR/python-packages"
mkdir -p "$runtime_lib"
export PYTHONPATH="$runtime_lib:${PYTHONPATH:-}"
sed "/^[[:space:]]*thop[[:space:]]*$/d" requirements.txt > "$TMPDIR/requirements-runtime.txt"
"$PYTHON_BIN" -m pip install \
  --target="$runtime_lib" --upgrade --no-cache-dir --progress-bar off \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/rocm6.4 \
  "torch==2.9.1+rocm6.4" "torchvision==0.24.1+rocm6.4" \
  "ultralytics-thop>=2.0.0" "numpy==2.1.1" -r "$TMPDIR/requirements-runtime.txt"

rgbt_model="${RGBT_MODEL:-$submit_dir/runs/qsub_90400.ypbs0.edu.tut.ac.jp/FLIR/FLIR-yolo11n-RGBT-midfusion/weights/best.pt}"
if [[ ! -r "$rgbt_model" ]]; then
  echo "[ERROR] RGBT model is not readable: $rgbt_model" >&2
  exit 2
fi

DATASET_ROOT="$dataset_root" "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from train_archive import prepare_dataset
prepare_dataset(Path(os.environ["DATASET_ROOT"]).resolve())
PY

data_yaml="$dataset_root/flir_yolo/flir-rgbt.yaml"
output_dir="$repo_stage_dir/runs/rgbt_interventions"
"$PYTHON_BIN" -u experiments/eval_rgbt_interventions.py \
  --rgbt-model "$rgbt_model" \
  --data "$data_yaml" \
  --output "$output_dir" \
  --imgsz "${IMGSZ:-640}" --batch "${BATCH:-16}" \
  --device "${DEVICE:-0}" --workers "${WORKERS:-4}" \
  --seed "${SEED:-0}" --conf "${CONF:-0.001}" --iou "${IOU:-0.7}" \
  --pairs visible infrared
