#!/usr/bin/env bash
# Run the screened GPT-760M comparison on one four-A40 host.
set -euo pipefail
output=$(realpath -m "$1")
snapshot=$(realpath "$2")
preflight=$(realpath "$3")
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
env_dir=${ALPA_RUNPOD_ENV:-/workspace/alpa-env}
export PATH="$env_dir/bin:$PATH" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
nvidia=$("$env_dir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia
for lib in "$nvidia"/*/lib; do
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export PATH="$nvidia/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$nvidia/cuda_nvcc"
mkdir -p "$output"
git rev-parse HEAD > "$output/git-revision.txt"
git status --porcelain > "$output/git-status.txt"
test ! -s "$output/git-status.txt"
nvidia-smi -L > "$output/gpus.txt"
nvidia-smi topo -m > "$output/topology.txt"
test "$(grep -c '^GPU ' "$output/gpus.txt")" -eq 4
test "$(grep -c 'NVIDIA A40' "$output/gpus.txt")" -eq 4
if ray status >/dev/null 2>&1; then
    echo 'Ray is already running' >&2
    exit 1
fi
ray start --head --num-gpus=4 --num-cpus=16 --include-dashboard=false --disable-usage-stats
trap 'ray stop --force > "$output/ray-stop.log" 2>&1' EXIT
timeout --kill-after=15s 4200 python benchmark/zero_bubble/joint_gpt760.py \
    "$snapshot" "$preflight" --gpu-output "$output"
