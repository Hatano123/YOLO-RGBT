#!/usr/bin/env bash
#PBS -N m3fd_interventions
#PBS -j oe
#PBS -l select=1:ncpus=8:ngpus=1
#PBS -l walltime=03:00:00

set -euo pipefail

submit_dir="${PBS_O_WORKDIR:-$PWD}"
job_tag="${PBS_JOBID:-manual_$(date +%Y%m%d_%H%M%S)}"
safe_job_tag="${job_tag//[^[:alnum:]_.-]/_}"
workdir="/tmp/${USER:-$(id -un)}_work/M3FD_eval_${safe_job_tag}"
repo_dir="$workdir/repo"
result_dir="$submit_dir/runs/m3fd_rgbt_interventions/${safe_job_tag}"
python_bin="${PYTHON_BIN:-/usr/local/python/bin/python3.13}"

# Fixed on purpose: never silently select newer weights or disposable /tmp data.
rgbt_model="/home/0/y263357/YOLOv11-RGBT/runs/qsub_91277.ypbs0.edu.tut.ac.jp/M3FD/M3FD-yolo11n-RGBT-midfusion/weights/best.pt"
data_yaml="/home/0/y263357/YOLOv11-RGBT/datasets/m3fd_eval_seed0/m3fd-rgbt.yaml"

cleanup() {
  status="$?"
  trap - EXIT
  if [[ -d "$repo_dir/runs/m3fd_rgbt_interventions" ]]; then
    mkdir -p "$result_dir"
    rsync -a "$repo_dir/runs/m3fd_rgbt_interventions/" "$result_dir/"
    echo "[INFO] synced results -> $result_dir"
  fi
  rm -rf -- "$workdir"
  exit "$status"
}
trap cleanup EXIT

for required in "$rgbt_model" "$data_yaml"; do
  if [[ ! -r "$required" ]]; then
    echo "[ERROR] fixed evaluation input is not readable: $required" >&2
    exit 2
  fi
done

mkdir -p "$repo_dir"
rsync -a --delete --exclude '.git/' --exclude '__pycache__/' --exclude '*.zip' --exclude 'runs/' \
  "$submit_dir/" "$repo_dir/"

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

output_dir="$repo_dir/runs/m3fd_rgbt_interventions"
echo "[INFO] fixed model : $rgbt_model"
echo "[INFO] durable data: $data_yaml"
"$python_bin" -u experiments/eval_rgbt_interventions.py \
  --rgbt-model "$rgbt_model" --data "$data_yaml" --output "$output_dir" \
  --imgsz 640 --batch 16 --device 0 --workers 4 --seed 0 \
  --conf 0.001 --iou 0.7 --pairs visible infrared
