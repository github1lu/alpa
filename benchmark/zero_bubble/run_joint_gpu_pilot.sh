#!/usr/bin/env bash
# Run either screening or the admitted timing arms on a two-GPU Ray mesh.
set -euo pipefail
phase=$1
output=$(realpath -m "$2")
case "$phase" in screen|time|balanced) ;; *) exit 2 ;; esac
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
env_dir=${ALPA_RUNPOD_ENV:-/workspace/alpa-env}
export PATH="$env_dir/bin:$PATH" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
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
allocated=$(grep -c '^GPU ' "$output/gpus.txt")
test "$allocated" -eq 2 || test "$allocated" -eq 4
test "$(grep -c 'NVIDIA A40' "$output/gpus.txt")" -eq "$allocated"
if ray status >/dev/null 2>&1; then
    echo 'Ray is already running' >&2
    exit 1
fi
ray start --head --num-gpus=2 --num-cpus=16 --include-dashboard=false --disable-usage-stats
trap 'ray stop --force > "$output/ray-stop-$phase.log" 2>&1' EXIT
driver=benchmark/zero_bubble/joint_gpu_pilot.py
arm() {
    local mode=$1 name=$2
    shift 2
    timeout --kill-after=15s 300 python "$driver" "$mode" "$output" "$output/$name.json" "$@"
}
if [[ "$phase" == screen ]]; then
    arm check smoke-stock --scale 1
    arm pick smoke-joint --scale 1
    for cut in A B; do
        for schedule in 1f1b zero_bubble; do
            arm profile "profile-$cut-$schedule" --cut "$cut" --schedule "$schedule"
        done
    done
    arm pick picked
elif [[ "$phase" == balanced ]]; then
    timeout --kill-after=15s 600 python "$driver" balanced "$output" \
        "$output/balanced.json" --order "$output/picked.json"
else
    read -r control picked <<< "$(python - "$output/assessment.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    result = json.load(f)
if not result['go']:
    sys.exit('The simulated gain did not meet the 5% gate')
print(result['control'], result['picked'])
PY
)"
    test "$control" = A || test "$control" = B
    test "$picked" = A || test "$picked" = B
    arm time first-stock --cut "$control"
    arm time first-joint --cut "$picked" --order "$output/picked.json"
    if [[ "$picked" != "$control" ]]; then
        arm time alternate-stock --cut "$picked"
    fi
    arm time reverse-joint --cut "$picked" --order "$output/picked.json"
    arm time reverse-stock --cut "$control"
fi
