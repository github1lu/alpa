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
