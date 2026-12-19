# Evaluating Alpa stage partitions under Zero Bubble

[evaluate_partitions.py](evaluate_partitions.py) tests whether stage boundaries
chosen for 1F1B still deliver good throughput under Zero Bubble. The default
sweep runs on a CPU with Python 3 and the standard library.

## Quick start

Run from the Alpa repository root (`finalproj/alpa`).

```sh
python3 benchmark/zero_bubble/evaluate_partitions.py --output partitions.csv
python3 -m unittest discover -s benchmark/zero_bubble
```

The sweep overwrites `partitions.csv` with one row per case. It combines four
synthetic profiles with 2, 3 and 4 stages and 4 and 16 microbatches. Transfer
and split overhead both default to zero.

## How to read the results

For each profile, pipeline depth and microbatch count, the harness selects
layer boundaries using the standard Alpa training objective. It then times
that same partition in simulation under 1F1B and the integrated Zero Bubble
planner. Finally, it finds the fastest partition by replaying **every**
contiguous partition at that depth under the same Zero Bubble planner.

- **Speedup** divides 1F1B time by Zero Bubble time with Alpa's cuts fixed.
- **Latency gap** measures how much longer Alpa's cuts take than the fastest
  Zero Bubble cuts, as a percentage of the fastest time. Zero is ideal.
  `zb_throughput_fraction` is the fastest time divided by Alpa's Zero Bubble time.
- `best_zb_at_min_peak` is the shortest Zero Bubble time among partitions
  minimizing the busiest stage's compute time. Compare it with `time_zb`
  and `best_zb_time` to distinguish tie-breaking effects from objective misses.
- Cuts are exclusive layer endpoints. For example, `(1, 3)` on four layers
  assigns layers [0], [1, 2], [3] to successive devices.

## Default sweep results

Alpa's objective selected a fastest partition in **21 of 24 cases**.
The table shows all three misses and one uniform comparison. Times are
simulated in the same arbitrary units as the input costs.

| Profile | Stages | Microbatches | 1F1B with Alpa cuts | ZB with Alpa cuts | Fastest ZB | Latency gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 4 | 16 | 171 | 156 | 156 | 0.00% |
| heavy_ends | 3 | 4 | 96 | 92 | 83 | 10.84% |
| heavy_ends | 3 | 16 | 312 | 308 | 299 | 3.01% |
| skewed | 3 | 4 | 109 | 104 | 101 | 2.97% |

Consider the two cases with three stages and four microbatches. On `heavy_ends`, choosing a different tied partition reduces
simulated time from 92 to 83. On `skewed`, Alpa's cuts improve from 109
under 1F1B to 104 under Zero Bubble, but a partition with a higher peak
stage cost finishes in 101.

## Custom layer costs

Supply a CSV in model order with header `F,B,W` and one row of positive
forward, input-gradient and weight-gradient durations per layer. Use the
same time unit for all costs, per-hop transfer and per-deferred-W overhead.

```sh
printf 'F,B,W\n5,1,5\n5,3,1\n6,3,1\n' > layers.csv
python3 benchmark/zero_bubble/evaluate_partitions.py --layers layers.csv \
  --stages 2 --microbatches 4,16 --transfer 0.1 --split-overhead 0.2
```

## Native Alpa planner

With this checkout's Alpa dependencies installed, run the default profiles
through the native planner. Execution times are still simulated.

```sh
PYTHONPATH=. python3 benchmark/zero_bubble/evaluate_partitions.py --native
```

The default uses `sum(stage costs) + (microbatches - 1) * max(stage costs)`
from `training_dp`. Each stage cost sums F+B+W over its layers, so the sum
is constant across partitions. The harness minimizes peak cost, preferring
later cuts on ties, matching the DP's threshold and traversal order for
exact integer costs. `--native` calls Alpa's actual `training_dp` and 1F1B
schedule generator, including the DP's float32 rounding and threshold
tolerance. Both modes use the checkout's Zero Bubble task order on a linear
graph. The DP prediction excludes transfer and split overhead. Replayed
times include the requested delays.

## Scope and limitations

The [Zero Bubble scheduler](../../alpa/pipeline_parallel/zero_bubble.py)
keeps the first stage's backward pass combined. Other stages can defer
weight gradients until after sending input gradients upstream. The scheduler
caps outstanding microbatches per stage at the pipeline depth.
The fastest result is specific to this scheduling policy and cost model.

This experiment isolates layer placement with one device per stage, one sharding
configuration and no memory feasibility filtering. The results are
simulated and exclude compiler and hardware effects. Use small profiles
because the search checks C(layers - 1, stages - 1) partitions per case.
Choose depths between two and the number of layers.

## Collecting costs from Alpa's automatic stage search

Enable the extra profiling pass when constructing the training method.

```python
method = alpa.PipeshardParallel(
    num_micro_batches=16,
    pipeline_schedule="1f1b",
    layer_option=alpa.AutoLayerOption(layer_num=4),
    stage_option=alpa.AutoStageOption(profile_fbw_costs=True),
)
```

The flag defaults to false. It applies to automatic stage construction.
Manual and uniform partitioning skip candidate profiling. Either training
schedule can collect the tables. Inference skips the extra pass.

Alpa writes `stage-costs-<timestamp>.npz` alongside its usual profile file.
The arrays have shape `(layers, layers, submesh choices, sharding configs)`.
Both layer endpoints are **inclusive** in these tables. The example reads
layers 1 through 3 on the first submesh and first sharding configuration.

```python
import numpy as np

with np.load(filename) as costs:
    idx = (1, 3, 0, 0)
    for key in ("overall", "forward", "backward", "weight"):
        print(key, costs[key][idx])
```

- `overall` is the original F + combined backward cost. The current DP
  uses this value and its original memory feasibility limits.
- `forward`, `backward` and `weight` are the F, B and W costs in seconds
  from the GPU profiler or the configured HLO time model. B produces
  gradients for earlier stages. W computes the remaining local gradients.
  Optimizer updates are excluded.
- For a stage starting at layer 0, B is zero and W contains the combined
  backward cost, matching the scheduler's W0 convention.
- Missing or unsupported splits have infinite cost. In individual mode
  the table sums per-layer profiles. Composition mode profiles entire
  spans and better captures changes to the split at a stage boundary.

Noninitial candidates require an extra compilation and profiling pass.
Alpa jointly auto-shards the split graph, so F + B + W can differ from
`overall`. The extra measurements never replace the original DP inputs.
To read the tables in a future DP, use
`overall, limits, phases = get_compute_cost(..., return_phase_costs=True)`
in `stage_construction.py`. The default return remains `overall, limits`.
The three tables are `phases.forward`, `phases.backward` and `phases.weight`.

### Solver objective accounting

The ILP objective is in solver cost units. Its selected node costs include
compute, communication and each resharding edge once, charged to the
second endpoint in serialized solver order. For a graph with known node
labels, `stage_plan.get_ilp_phase_costs(node_phases)` groups these terms.
Supply one label (`F`, `B` or `W`) per solver node, in solver order.
The stock XLA callback supplies no node phase labels. The automatic
tables above use the sharded modules directly, so they require no labels.
The raw profile records retain the original and split graph objectives
as `auto_sharding_objective` and `split_auto_sharding_objective` when
the solver ran.
