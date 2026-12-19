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

### Original inter-operator placement and ZeroBubble DP tuning

Run this on an idle four-GPU pod. The first command uses Alpa's original
inter-operator DP, with six automatically clustered layers by default, to
search stage boundaries and physical/logical submeshes. It writes a placement
per microbatch count and replays the same placement for both schedules. The
F/B/W profile is collected alongside the original costs for later reuse.

```bash
baseline=/workspace/results/original-dp
bash benchmark/zero_bubble/run_runpod.sh baseline "$baseline" --profile-fbw
PYTHONPATH=. /workspace/alpa-env/bin/python benchmark/zero_bubble/tune_zb_stage_dp.py \
    "$baseline/placement-4.json" /workspace/results/zb-dp-tuning
```

The tuner expects the original benchmark's default single-host, four-GPU
search space. It reads the trusted NumPy profile cache next to the placement
file. Each trial runs the parameterized DP, then simulates the existing
ZeroBubble task order with the selected F/B/W timings. A trial's `placement`
identifies matching placements across parameter settings. Original Alpa's
memory profile limits screen the candidates. A GPU replay verifies that a split
placement compiles, trains within memory, and passes the one-step numerical
check. Scheduling simulation models a linear dependency chain with constant
transfer cost and omits optimizer and runtime overhead. A measured comparison
uses the median of the same 20 steady-state steps with five warmups.

For each distinct candidate, use its saved placement directory.

```bash
bash benchmark/zero_bubble/run_runpod.sh replay /workspace/results/zb-dp-time-01 \
    --placement-dir /workspace/results/zb-dp-tuning/dp-01 \
    --reference-placement-dir "$baseline" --zero-bubble-only
```

`AutoStageOption(zb_bubble_alpha=2.0, zb_bubble_weight=1.0)` selects the same
DP through Alpa's automatic ZeroBubble path. `cached_profile_result` accepts the
corresponding measured profile cache, keyed by the layer, mesh, and sharding
search configuration. Keep caches paired with their benchmark configuration.

The independent `profiled_hill_climb.py` experiment moves boundaries directly
and holds the physical mesh sequence fixed. `hill_climb_study.py` evaluates
those neighborhoods and exploratory surrogates using synthetic data.

### Compare objective families from a cached Alpa run

Export the original profile and memory tables using Alpa's benchmark environment.
The placement JSON and its trusted NumPy cache must be in the same directory.
For a small case, the exporter also writes every placement passing the shared
profile and memory screens.

```bash
python benchmark/zero_bubble/placement_pool.py \
    "$baseline/placement-4.json" snapshot.json feasible-pool.json
```

The remaining scripts use ordinary Python and the portable snapshot. They
verify the analytical DP results against the complete small pool, compare the
analytical and replay rankings, and evaluate frozen settings on separately
seeded synthetic workloads.

```bash
python benchmark/zero_bubble/compare_zb_cost_models.py snapshot.json comparison.json
python benchmark/zero_bubble/validate_zb_cost_models.py comparison.json synthetic-heldout.json
```

The GPU benchmark still uses the original placement plus ZeroBubble as the
control. When replaying a finalist, translate its pool entry into the original
placement JSON format by replacing `stage_option`, and retain the original
layer count, microbatch count, and microbatch size.
