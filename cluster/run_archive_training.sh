#!/usr/bin/env bash
set -euo pipefail

runtime_lib="${TMPDIR:?TMPDIR is required}/python-packages"
python_bin="${PYTHON_BIN:-/usr/local/python/bin/python3.13}"

mkdir -p "$runtime_lib"
export PYTHONPATH="$runtime_lib:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "[INFO] Python: $python_bin"
echo "[INFO] installing project dependencies with ROCm PyTorch into $runtime_lib"
runtime_requirements="$TMPDIR/requirements-runtime.txt"
sed "/^[[:space:]]*thop[[:space:]]*$/d" requirements.txt > "$runtime_requirements"
"$python_bin" -m pip install \
  --target="$runtime_lib" --upgrade --no-cache-dir --progress-bar off \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/rocm6.4 \
  "torch==2.9.1+rocm6.4" "torchvision==0.24.1+rocm6.4" "ultralytics-thop>=2.0.0" "numpy==2.1.1" \
  -r "$runtime_requirements"

"$python_bin" - <<'PY'
import torch
import numpy as np

print(
    f"[INFO] torch={torch.__version__}, HIP={torch.version.hip}, "
    f"GPU available={torch.cuda.is_available()}"
)
if "+rocm" not in torch.__version__ or torch.version.hip is None:
    raise RuntimeError(f"ROCm PyTorch is not installed: {torch.__version__}")
if not torch.cuda.is_available():
    raise RuntimeError("The allocated AMD GPU is not visible to PyTorch")
print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
if not hasattr(np, "trapz"):
    raise RuntimeError(f"NumPy {np.__version__} does not provide np.trapz")
print(f"[INFO] NumPy: {np.__version__}, np.trapz available")
PY

exec "$python_bin" -u train_archive.py
