# Comparing 1F1B and experimental zero-bubble scheduling

See the [partition evaluation guide](README_partitions.md) to test how
close Alpa's standard stage boundaries come to the fastest partition
under Zero Bubble.

## Simulation

Run from the Alpa repository root with Python 3. No GPU or packages are
required for the default sweep.

```sh
python3 benchmark/zero_bubble/evaluate.py --output sweep.csv
python3 benchmark/zero_bubble/evaluate.py --stages 4,8 --microbatches 8,16,32 \
  --match-peak --costs 1 1 1 --transfer 0 --output capped.csv --trace tasks.csv
python3 -m unittest discover -s benchmark/zero_bubble
```

The default baseline reproduces the per-mesh order in
`alpa/pipeline_parallel/schedules.py` (PipeDreamFlush). With Alpa dependencies
installed, prefix the command with `PYTHONPATH=.` and add `--native` to read
that order from this checkout. Both modes simulate execution as soon as
dependencies and the local mesh permit. Neither runs a training step.

- Supply forward, input-gradient and weight-gradient durations in that order
  with `--costs`. The default uses one time unit each. 1F1B runs a combined
  backward (BW) costing B + W before releasing the upstream gradient.
- The experimental zero-bubble heuristic splits backward into B and W.
  It sends the gradient after B and picks ready work in B, F, W priority
  order, FIFO within each type. It can leave bubbles and is not optimal.
- `--transfer` adds a delay per forward activation or backward gradient hop.
  Transfers can overlap compute without contention. Stages are identical.
  The model excludes optimizer steps, synchronization, compiler effects,
  rematerialization and extra kernel launch costs.
- Peak live batches counts outstanding forwards through weight-gradient
  completion on the busiest stage. It is a memory proxy, not bytes.
  The default permits unlimited retention. `--match-peak` limits every stage
  to the largest 1F1B count across stages, min(stages, microbatches).
- Utilization is busy time divided by total stage capacity over the
  step. Bubble is its complement. Speedup is baseline time divided by
  candidate time for the same case. Throughput counts microbatches per
  time unit. Compare rows at fixed microbatch size. CSV files are overwritten.

## Experimental Alpa integration

Select `PipeshardParallel(pipeline_schedule="zero_bubble", ...)`. The default
remains `1f1b`. The compiler splits each noninitial backward JAXPR into
the equations required to send gradients upstream (B) and the remaining
local work (W). B saves shared intermediates for W. Mesh zero keeps its
combined backward because it has no upstream consumer. The planner issues
ready tasks in B, F, W order and caps outstanding microbatches per mesh at
the pipeline depth. The optimizer runs after all microbatches finish.

This naive policy uses the existing stage partitioner and runtime. It
requires at least two meshes, pure backward computations, and both local
and upstream gradients on each noninitial stage. Opaque operations such
as rematerialized calls stay together, which can limit how much work moves
to W. The cap does not ensure equal memory use. Extra buffers and less
intermediate donation may increase peak memory. Bubbles can remain.

To simulate the integrated planner on a linear graph without JAX, run

```sh
python3 benchmark/zero_bubble/evaluate.py --integrated-order --trace tasks.csv
```

This replays per-mesh order with synthetic durations and idealized transfers.
The default simulation instead makes decisions at simulated task completion
times and also splits mesh zero. Neither mode measures GPU performance.

## Real Alpa training benchmark

Run from the repository root with this checkout's Alpa dependencies and a
Ray GPU cluster running. The default case uses four GPUs on one host.

```sh
# First compare MLP loss, parameters and optimizer state with serial training
PYTHONPATH=. python3 tests/pipeline_parallel/test_zero_bubble.py
# Optional control
python3 benchmark/zero_bubble/benchmark_runtime.py --candidate gpipe --output control.json
# Compare 1F1B with the experimental zero_bubble integration
python3 benchmark/zero_bubble/benchmark_runtime.py --output runtime.json
```

An unregistered candidate yields "unsupported" once
Alpa imports. Missing dependencies and execution errors yield "failed".
Incomplete pairs exit nonzero with a null comparison. No simulation is
substituted. GPipe is only a control.

Each schedule runs in a fresh driver with identical GPT-125M synthetic
training inputs, one GPU per pipeline stage, fixed uniform partitioning,
and 16 microbatches of one sequence each. Use --help for settings. Choose a
stage count dividing the layer count. The default 12 steps include two
warmups discarded by Alpa. The report records synchronized execution times
excluding compilation and driver overhead, median throughput and maximum
allocated device bytes. Positive latency_change_percent or speedup below
one means the candidate was slower. Repeat pairs on an idle cluster to
assess noise. Synthetic timings do not validate gradient correctness.

## Sensitivity to split overhead

```sh
python3 benchmark/zero_bubble/evaluate.py --match-peak --stages 4 --microbatches 16 --split-overhead 0.5
```

This hypothetical penalty adds half a time unit to each W task. Utilization
counts that overhead as busy time, so use speedup to judge performance.
The penalty is user supplied and has not been measured on Alpa.
