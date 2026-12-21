#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || ! "${1:-}" =~ ^(timing|baseline|replay|repeat|profile|profile-worker)$ ]] ||
   [[ "$1" == repeat && $# -lt 3 ]] ||
   [[ "$1" =~ ^(timing|profile|profile-worker)$ && ( $# -gt 3 || ! "${3:-2}" =~ ^[24]$ ) ]]; then
    echo "Usage: bash $0 timing|profile NEW_OUTPUT_DIRECTORY [2|4]" >&2
    echo "       bash $0 baseline|replay NEW_OUTPUT_DIRECTORY [BENCHMARK_OPTIONS...]" >&2
    echo "       bash $0 repeat NEW_OUTPUT_DIRECTORY VERIFIED_PLACEMENT_JSON" >&2
    exit 2
fi
mode=$1
output=$2
pipeline_stages=${3:-2}
script=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")
repo=$(git -C "$(dirname "$script")" rev-parse --show-toplevel)
env_dir=${ALPA_RUNPOD_ENV:-/workspace/alpa-env}
export PATH="$env_dir/bin:$PATH"
# Ray workers must import Alpa from the same checkout as the driver.
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
nvidia_root=$("$env_dir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia
for lib in "$nvidia_root"/*/lib; do
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export PATH="$nvidia_root/cuda_nvcc/bin:$PATH"
if [[ "${XLA_FLAGS:-}" != *--xla_gpu_cuda_data_dir=* ]]; then
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$nvidia_root/cuda_nvcc"
fi
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1

if [[ "$mode" == repeat ]]; then
    placement=$(realpath "$3")
    read -r model microbatches microbatch_size <<< "$("$env_dir/bin/python" -c '
import json, sys
with open(sys.argv[1]) as stream:
    placement = json.load(stream)
print(placement.get("model", "350M"), placement["microbatches"], placement["microbatch_size"])
' "$placement")"
fi

if [[ "$mode" != profile-worker ]]; then
    mkdir -p "$(dirname "$output")"
    mkdir "$output"
    output=$(cd "$output" && pwd)
    git -C "$repo" rev-parse HEAD >"$output/git-revision.txt"
    git -C "$repo" status --porcelain >"$output/git-status.txt"
    nvidia-smi >"$output/nvidia-smi.txt"
    nvidia-smi topo -m >"$output/topology.txt"
fi
cd "$repo"
driver=benchmark/zero_bubble/benchmark_mccleary.py

if [[ "$mode" == profile ]]; then
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --cuda-trace-scope=process-tree --trace-fork-before-exec=true \
        --cuda-flush-interval=100 --export=sqlite -o "$output/sweep" \
        bash "$script" profile-worker "$output" "$pipeline_stages"
    python benchmark/zero_bubble/summarize_nsys.py "$output/sweep.sqlite" \
        >"$output/kernel-summary.json"
    exit
fi

if ray status >/dev/null 2>&1; then
    echo "A Ray runtime is already running. Use an idle Pod or stop that runtime before starting this benchmark." >&2
    exit 1
fi
ray start --head --num-gpus=4 --num-cpus=16 --include-dashboard=false --disable-usage-stats
trap 'ray stop --force >"$output/ray-stop.log" 2>&1' EXIT

if [[ "$mode" == timing ]]; then
    unset ALPA_PROFILE_NVTX
    python "$driver" --pipeline-stages "$pipeline_stages" --microbatches 4,8,16 --warmup 5 --steps 20 \
        --timeout 300 --output "$output"
elif [[ "$mode" == baseline ]]; then
    unset ALPA_PROFILE_NVTX
    python "$driver" --auto-layers "${ALPA_AUTO_LAYERS:-6}" --microbatches 4 \
        --warmup 5 --steps 20 --timeout 3600 "${@:3}" --output "$output"
elif [[ "$mode" == replay ]]; then
    unset ALPA_PROFILE_NVTX
    python "$driver" --microbatches 4 --timeout 3600 "${@:3}" --output "$output"
elif [[ "$mode" == repeat ]]; then
    unset ALPA_PROFILE_NVTX
    python "$driver" --child --model "$model" --schedule zero_bubble \
        --placement "$placement" --microbatches "$microbatches" \
        --microbatch-size "$microbatch_size" --warmup 5 --steps 40 \
        --result "$output/time-zero_bubble-$microbatches.json"
else
    export ALPA_PROFILE_NVTX=1
    for count in 4 8 16; do
        for schedule in 1f1b zero_bubble; do
            case_path="$output/$schedule-$count"
            printf 'Profiling %s at %s microbatches\n' "$schedule" "$count"
            python "$driver" --child --pipeline-stages "$pipeline_stages" \
                --schedule "$schedule" --microbatches "$count" \
                --warmup 5 --steps 3 --result "$case_path.json" >"$case_path.log" 2>&1
        done
    done
fi
