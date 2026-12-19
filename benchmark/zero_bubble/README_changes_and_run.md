# ZeroBubble changes and GPT-350M benchmark

This guide explains the Alpa changes and how to run the four-GPU benchmark
on Yale McCleary. Use a checkout containing the changes described here.

## What changed

Alpa's existing 1F1B schedule uses a forward task and a combined backward
task for each microbatch. The ZeroBubble integration splits each noninitial
stage's backward graph into an upstream input-gradient task (B) and a
remaining local weight-gradient task (W). The first stage keeps its combined
backward task because it has no preceding stage to unblock.

- The graph split and greedy scheduler are in
  alpa/pipeline_parallel/zero_bubble.py. Ready tasks are prioritized B,
  then F, then W. This policy can still leave bubbles.
- alpa/pipeline_parallel/schedules.py registers zero_bubble alongside 1f1b.
- alpa/pipeline_parallel/compile_executable.py splits the graph when
  ZeroBubble is selected and passes the schedule to Alpa's existing runtime
  emitter. It conservatively disables intermediate buffer donation for
  ZeroBubble.
- alpa/shard_parallel/auto_sharding.py records selected ILP node costs
  without changing the ILP objective.
- alpa/pipeline_parallel/stage_profiling.py can optionally compile and
  profile candidate stages as F, B, and W modules. The original total
  stage cost continues to feed the existing stage-selection DP.

Automatic stage search can enable the additional profiles with
alpa.AutoStageOption(profile_fbw_costs=True). Alpa then writes a
stage-costs-<timestamp>.npz file containing overall, forward, backward,
and weight arrays. These arrays prepare for a future ZeroBubble-aware DP.
The GPT benchmark below fixes two stage boundaries. It exercises Alpa's
production intra-operator ILP, but does not run the automatic stage DP or
write the phase-cost file.

## What the benchmark runs

benchmark/zero_bubble/benchmark_mccleary.py runs GPT-350M training with
FP16 model computation, AdamW, synthetic token inputs, two pipeline stages,
and two A100 GPUs per stage. Alpa's ILP chooses sharding within each stage.
It compares the 1f1b and zero_bubble schedules using the same workload.

Before timing, it runs one update per schedule in separate driver processes
and compares every parameter and optimizer-state array. It then runs each
timing case in a fresh process. Defaults are five warmup steps, 20 measured
steps, and microbatch counts of 4, 8, and 16 with one sequence per
microbatch. Each schedule pair uses the same effective batch size. The
effective batch size changes across microbatch counts.

## Prepare the cluster environment

The Slurm script expects an existing Conda environment named alpa-env.
It does not install dependencies. This checkout requires an Alpa-compatible
JAX stack, including Alpa's modified jaxlib. Check docs/install.rst and the
cluster environment before running. The script requests four A100 80 GB
GPUs on one node. It prints GPU details, checks imports and Alpa's
installation test, then starts Ray.

Confirm that your account can use the gpu partition and the a100-80g node
constraint. McCleary availability may change.

## Submit

From the Alpa checkout root on McCleary, run

~~~bash
sbatch benchmark/zero_bubble/submit_mccleary.sbatch
~~~

To change the environment or benchmark length, export variables before
submitting.

~~~bash
export ALPA_CONDA_ENV=alpa-env
export ALPA_MICROBATCHES=4,8,16
export ALPA_MICROBATCH_SIZE=1
export ALPA_WARMUP=5
export ALPA_STEPS=20
sbatch benchmark/zero_bubble/submit_mccleary.sbatch
~~~

The job writes its Slurm log to alpa-gpt350-<job-id>.out and JSON results
to results/mccleary-<job-id>/ by default. Set ALPA_BENCH_OUTPUT to select
a different result directory.

## Read the results

- The check-1f1b and check-zero_bubble JSON files record numerical-check
  status for the first microbatch count. The benchmark stops if a check fails.
- The time-<schedule>-<count>.json files contain raw step times, median
  step time, tokens per second, maximum GPU allocation, sampled GPU
  utilization, compilation time, and ILP objectives.
- summary.json groups paired results. Its speedup is the 1F1B median step
  time divided by the ZeroBubble median step time. A value above one means
  ZeroBubble was faster.

The schedule_slot_bubble_fraction field counts empty positions in Alpa's
schedule. Tasks can have different durations, so this is a schedule estimate.
The gpu_utilization_mean_percent field comes from periodic nvidia-smi
samples during measured steps. Neither field directly measures time spent
in pipeline bubbles.

To benchmark a modified optimizer, run the same script from both Alpa
checkouts with matching settings and compare their summary.json files.
Each result records its Git revision and whether the checkout has
uncommitted changes. Both checkouts need the same ZeroBubble scheduler
for a controlled optimizer comparison.

## Validation status

Python syntax, shell syntax, and command-line validation were checked
locally. Full GPU execution, numerical equivalence, and performance results
still require a compatible McCleary environment.
