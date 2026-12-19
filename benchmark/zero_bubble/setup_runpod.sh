#!/usr/bin/env bash
# Install the legacy Alpa GPU stack alongside the Pod image's system Python.
set -euo pipefail
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
env_dir=${ALPA_RUNPOD_ENV:-/workspace/alpa-env}

if [[ ! -x "$env_dir/bin/python" ]]; then
    uv venv --python 3.9 "$env_dir"
fi
python="$env_dir/bin/python"
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 9), sys.version'
jaxlib=https://github.com/alpa-projects/alpa/releases/download/v0.2.3/jaxlib-0.3.22%2Bcuda113.cudnn820-cp39-cp39-manylinux2014_x86_64.whl
uv pip install --python "$python" -e "$repo" \
    setuptools==80.9.0 wheel numpy==1.26.4 scipy==1.11.4 optax==0.1.4 \
    ray==2.9.3 cupy-cuda11x==13.6.0 nvtx==0.2.17 "$jaxlib" \
    nvidia-cuda-runtime-cu11==11.8.89 nvidia-cuda-nvcc-cu11==11.8.89 \
    'nvidia-cublas-cu11<12' nvidia-cudnn-cu11==8.9.6.50 \
    nvidia-nccl-cu11==2.21.5 nvidia-cufft-cu11 nvidia-curand-cu11 \
    nvidia-cusolver-cu11 nvidia-cusparse-cu11
uv pip check --python "$python"
