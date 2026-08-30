#!/usr/bin/env bash
set -euo pipefail

# Edit these defaults or override them as environment variables when submitting.
: "${RGBT_MODEL:=runs/LLVIP/your-rgbt-run/weights/best.pt}"
: "${RGB_MODEL:=}"  # Optional. Empty means A/B/C only.
: "${DATA_YAML:=ultralytics/cfg/datasets/LLVIP-rgbt.yaml}"
: "${OUTPUT_DIR:=runs/rgbt_interventions/exp01}"
: "${IMGSZ:=640}"
: "${BATCH:=16}"
: "${DEVICE:=0}"
: "${WORKERS:=2}"
: "${SEED:=0}"
: "${CONF:=0.001}"
: "${IOU:=0.7}"
: "${RGB_DIR_TOKEN:=visible}"
: "${THERMAL_DIR_TOKEN:=infrared}"
: "${DAY_TOKEN:=day}"
: "${NIGHT_TOKEN:=night}"
: "${PYTHON_BIN:=python}"

# Example: QSUB_RESOURCE='-l select=1:ncpus=8:ngpus=1 -l walltime=06:00:00'
: "${QSUB_RESOURCE:=-l select=1:ncpus=8:ngpus=1 -l walltime=06:00:00}"
: "${QSUB_QUEUE:=}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$script_dir/.." && pwd)"
job_script="$script_dir/qsub_rgbt_interventions.sh"

if ! command -v qsub >/dev/null 2>&1; then
  echo "[ERROR] qsub was not found" >&2
  exit 1
fi
if [[ ! -f "$repo_dir/$RGBT_MODEL" && ! -f "$RGBT_MODEL" ]]; then
  echo "[ERROR] RGBT_MODEL was not found: $RGBT_MODEL" >&2
  exit 1
fi
if [[ -n "$RGB_MODEL" && ! -f "$repo_dir/$RGB_MODEL" && ! -f "$RGB_MODEL" ]]; then
  echo "[ERROR] RGB_MODEL was not found: $RGB_MODEL" >&2
  exit 1
fi
if [[ ! -f "$repo_dir/$DATA_YAML" && ! -f "$DATA_YAML" ]]; then
  echo "[ERROR] DATA_YAML was not found: $DATA_YAML" >&2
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

export RGBT_MODEL RGB_MODEL DATA_YAML OUTPUT_DIR IMGSZ BATCH DEVICE WORKERS SEED
export CONF IOU RGB_DIR_TOKEN THERMAL_DIR_TOKEN DAY_TOKEN NIGHT_TOKEN PYTHON_BIN

echo "[INFO] submitting RGBT intervention evaluation"
echo "[INFO] RGBT model : $RGBT_MODEL"
echo "[INFO] RGB model  : ${RGB_MODEL:-<not set; A/B/C only>}"
echo "[INFO] data       : $DATA_YAML"
echo "[INFO] output     : $OUTPUT_DIR"

cd "$repo_dir"
qsub "${qsub_args[@]}" \
  -v RGBT_MODEL,RGB_MODEL,DATA_YAML,OUTPUT_DIR,IMGSZ,BATCH,DEVICE,WORKERS,SEED,CONF,IOU,RGB_DIR_TOKEN,THERMAL_DIR_TOKEN,DAY_TOKEN,NIGHT_TOKEN,PYTHON_BIN \
  "$job_script"
