# GPT-350M benchmark on McCleary

This benchmark runs GPT-350M training on four visible A100 GPUs in one node.
Two pipeline stages each receive a two-GPU mesh. Alpa's production
auto-sharding ILP chooses sharding within each mesh. Stage boundaries use
the same fixed uniform partition for both schedules. The existing Alpa
inter-operator DP does not run in this fixed two-stage configuration.

The driver compares 1F1B and the checkout's greedy ZeroBubble scheduler.
It performs a one-step numerical check of every parameter and optimizer
state leaf before measuring throughput. Each case runs in a fresh Python
process on the same Ray cluster. Each run uses the same FP16 GPT model,
AdamW optimizer, input tokens, batch size for its microbatch count, and
stage placement. No external dataset is required.

Run from the repository root after installing a compatible Alpa fork and
Ray environment.

```sh
sbatch benchmark/zero_bubble/submit_mccleary.sbatch
```

Set `ALPA_CONDA_ENV`, `ALPA_MICROBATCHES`, `ALPA_STEPS`, or
`ALPA_BENCH_OUTPUT` in the submission environment to change defaults.
The Slurm script does not install packages. Check the allocation and
constraint names using `sinfo` before submitting, since McCleary access
can change.

The output directory contains a JSON result for each run and
`summary.json`. Successful timing cases contain synchronized per-step
latencies, median latency, tokens per second, maximum GPU bytes,
sampled GPU utilization, the selected ILP objectives, and the compiled
schedule name. Compilation time and warmups are separate. The reported
`schedule_slot_bubble_fraction` counts empty scheduling slots. Slots
can have different operation durations, so this is a scheduling proxy,
not measured GPU idle time. Sampled utilization is a separate hardware
measure. The reported memory value is the largest worker allocation,
not the sum across four GPUs.

Run the same command from each Alpa checkout to compare an original
optimizer against a proposed variant. Each checkout needs the same
ZeroBubble graph transformation and scheduler. Use the saved Git revision
and dirty flag to identify results. The initial within-checkout comparison
isolates the schedule with original optimizer objectives.

The script fails rather than publishing a speedup when correctness,
compatibility, ILP instrumentation, or timing checks fail. The equality
tolerance defaults to 1e-2 absolute and relative for FP16 training.
Check the raw results and choose a tighter tolerance if the hardware
and implementation permit it.

## Reproduce the Runpod launch profiling experiment

Use one Linux Pod with four matching A40 or 80 GB A100 GPUs. The Pod needs
`uv`, an NVIDIA driver, and `nsys` for profiling. Clone this repository
and check out the recovery branch or the exact commit you want to measure.
Run from the checkout root.

```bash
bash benchmark/zero_bubble/setup_runpod.sh
bash benchmark/zero_bubble/run_runpod.sh timing /workspace/results/a40-timing
bash benchmark/zero_bubble/run_runpod.sh profile /workspace/results/a40-profile
```

Both runs use the same NCCL settings that let the original A40 benchmark
finish. They set `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` and forward
them to Ray workers. The timing sweep runs five warmups and 20 timed steps
per schedule at 4, 8, and 16 microbatches. The profiling sweep marks three
post-warmup steps per case and starts Ray under Nsight so worker processes
are traced. It adds a 100 ms CUDA trace flush interval to address incomplete
worker traces seen on the original Pod. That change still needs validation
on GPU hardware. The analyzer requires kernel activity on all four physical
GPUs in every measured step. Host launch calls and GPU kernel executions
are reported separately. The launch API count covers traced CUDA kernel
launch calls, with nested runtime and driver calls counted once.

Use a new output directory for each run. Copy the timing JSON and profile
artifacts off the Pod, or write them to persistent storage. The checkout
records the Git revision and working tree status with each run.
