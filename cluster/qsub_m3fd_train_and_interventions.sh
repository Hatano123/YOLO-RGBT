#!/usr/bin/env bash
#PBS -N m3fd_rgbt_sym
#PBS -j oe
#PBS -l select=1:ncpus=8:ngpus=1
#PBS -l walltime=12:00:00

set -euo pipefail

submit_dir="${PBS_O_WORKDIR:-$PWD}"
job_tag="${PBS_JOBID:-manual_$(date +%Y%m%d_%H%M%S)}"
safe_job_tag="${job_tag//[^[:alnum:]_.-]/_}"
workdir="/tmp/${USER:-$(id -un)}_work/M3FD_${safe_job_tag}"
repo_dir="$workdir/repo"
dataset_root="$workdir/dataset"
archive_path="$submit_dir/M3FD.zip"
result_dir="$submit_dir/runs/qsub_${safe_job_tag}"
python_bin="${PYTHON_BIN:-/usr/local/python/bin/python3.13}"

cleanup() {
  status="$?"
  trap - EXIT
  if [[ -d "$repo_dir/runs" ]]; then
    mkdir -p "$result_dir"
    rsync -a "$repo_dir/runs/" "$result_dir/"
    echo "[INFO] synced results to $result_dir"
  fi
  rm -rf -- "$workdir"
  exit "$status"
}
trap cleanup EXIT

mkdir -p "$repo_dir" "$dataset_root"
echo "[INFO] staging repository in $repo_dir"
rsync -a --delete --exclude '.git/' --exclude '__pycache__/' --exclude '*.zip' --exclude 'runs/' \
  "$submit_dir/" "$repo_dir/"

echo "[INFO] testing and extracting $archive_path"
"$python_bin" -m zipfile -t "$archive_path"
"$python_bin" -m zipfile -e "$archive_path" "$dataset_root"

export DATASET_ROOT="$dataset_root"
export TMPDIR="$workdir/tmp"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export TORCH_HOME="$TMPDIR/torch-cache"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$MPLCONFIGDIR"

cd "$repo_dir"
runtime_lib="$TMPDIR/python-packages"
mkdir -p "$runtime_lib"
export PYTHONPATH="$runtime_lib:${PYTHONPATH:-}"
sed "/^[[:space:]]*thop[[:space:]]*$/d" requirements.txt > "$TMPDIR/requirements-runtime.txt"
"$python_bin" -m pip install --target="$runtime_lib" --upgrade --no-cache-dir --progress-bar off \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/rocm6.4 \
  'torch==2.9.1+rocm6.4' 'torchvision==0.24.1+rocm6.4' 'ultralytics-thop>=2.0.0' \
  'numpy==2.1.1' -r "$TMPDIR/requirements-runtime.txt"

"$python_bin" - <<'PY'
import torch
if torch.version.hip is None or not torch.cuda.is_available():
    raise RuntimeError("Allocated AMD GPU is not available through ROCm PyTorch")
print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}", flush=True)
PY

"$python_bin" -u train_m3fd_archive.py
