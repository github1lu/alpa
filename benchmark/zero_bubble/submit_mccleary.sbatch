#!/usr/bin/env bash
#SBATCH --job-name=alpa-gpt350-zb
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:4
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=alpa-gpt350-%j.out

set -euo pipefail

module load miniconda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ALPA_CONDA_ENV:-alpa-env}"

cd "${SLURM_SUBMIT_DIR}"
test -f benchmark/zero_bubble/benchmark_mccleary.py
command -v nvidia-smi
command -v ray
python -c 'import alpa, jax, ray; print("Alpa", alpa.__version__, "JAX", jax.__version__, "Ray", ray.__version__)'
nvidia-smi
nvidia-smi topo -m

ray start --head --num-gpus=4 --num-cpus="${SLURM_CPUS_PER_TASK}"
trap 'ray stop --force' EXIT
python -m alpa.test_install

python benchmark/zero_bubble/benchmark_mccleary.py \
  --microbatches "${ALPA_MICROBATCHES:-4,8,16}" \
  --microbatch-size "${ALPA_MICROBATCH_SIZE:-1}" \
  --warmup "${ALPA_WARMUP:-5}" \
  --steps "${ALPA_STEPS:-20}" \
  --output "${ALPA_BENCH_OUTPUT:-results/mccleary-${SLURM_JOB_ID}}"
