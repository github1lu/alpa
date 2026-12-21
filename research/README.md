# Alpa and ZeroBubble implementation

This fork adds a split-backward ZeroBubble schedule and tools for comparing Alpa’s original stage placement with placements chosen using ZeroBubble phase costs.

## What changed on `main`

- **Pipeline compiler and scheduler.** Selecting `PipeshardParallel(pipeline_schedule="zero_bubble")` splits backward work on noninitial stages into input-gradient and weight-gradient tasks. The first stage keeps its combined backward task. A dependency-aware scheduler sends the task order through Alpa’s existing instruction emitter.
- **Profiling and placement.** `AutoStageOption(profile_fbw_costs=True)` collects forward, input-gradient, and weight-gradient timings alongside the original stage profiles. Setting `zb_bubble_alpha` opts into the ZeroBubble bubble-penalty placement DP. The original placement DP remains the default. The other cost families run through the offline comparison driver.
- **Benchmark and CPU tools.** The GPT-350M and GPT-760M runners can load saved placements, compare numerical updates, and record synchronized GPU time, wall time, and peak allocated memory. Separate CPU tools replay schedules and model transfer contention and logical buffer lifetimes.

## Reproduce or inspect

- Use the [benchmark and Runpod setup guide](../benchmark/zero_bubble/README_mccleary.md) for GPU launch and placement replay. The executable entry points are [the GPT benchmark](../benchmark/zero_bubble/benchmark_mccleary.py) and [the Runpod launcher](../benchmark/zero_bubble/run_runpod.sh).
- Use the [offline cost-model comparison driver](../benchmark/zero_bubble/compare_zb_cost_models.py) and [phase stress script](../benchmark/zero_bubble/phase_stress.py) with archived profiles. See [studies 1–5 and archived evidence](steps-01-05.md) for the original benchmark results.
- Run the CPU benchmark tests from the repo root in the pinned Alpa-compatible Python environment:

```sh
PYTHONPATH=. JAX_PLATFORM_NAME=cpu python -B -m unittest discover -s benchmark/zero_bubble -p 'test_*.py'
```

## Separate joint compiler prototype

The [joint prototype at the submitted revision](https://github.com/github1lu/alpa/tree/5817bac1d9bb872db0b9bc9bed921f7db3ea3de1) adds an opt-in search over stage placements and legal task orders, explicit-order replay, and CPU logical-memory admission. It includes separate GPU pilot runners for the small fixture and GPT-760M. The submission packages that revision as a separate source appendix.
