# Studies 1–5

Four-A40 GPT-350M experiments with synthetic training inputs. The tables report measured GPU update times or simulated makespan as labeled.

## 1. Fixed placement, two pipeline stages

We initially bypassed Alpa's **inter-operator placement search**. The benchmark fixed the stage boundaries and assigned two GPUs to each stage. Alpa could still choose **intra-operator sharding** across the two GPUs within a stage.

The session record reports a smoke test at four microbatches with one warmup and two measured steps per schedule. It reports that both schedules passed the one-step numerical comparison and timed nearly identically. The raw smoke-test log is absent from the local archive. The full sweep and a diagnostic rerun each used five warmups and 20 measured steps per schedule. Both sweeps favored 1F1B at every microbatch count.

| Microbatches | Full sweep 1F1B | Full sweep ZeroBubble | Diagnostic rerun 1F1B | Diagnostic rerun ZeroBubble |
|---:|---:|---:|---:|---:|
| 4 | 200.58 ms | 226.11 ms | 214.34 ms | 226.65 ms |
| 8 | 389.84 ms | 432.25 ms | 365.57 ms | 430.52 ms |
| 16 | 733.70 ms | 862.45 ms | 699.95 ms | 851.87 ms |

[Recovered two-stage medians](../benchmark/zero_bubble/a40_timing_recovery.csv)

## 2. Fixed placement, four pipeline stages

We increased PP to four and kept stage boundaries fixed. Each stage had one A40, so there was **zero intra-stage GPU sharding**. Pipeline transfers still occurred between stages. Both schedules passed the one-step check at four microbatches, with all 883 parameter and optimizer-state arrays matching exactly. The timing sweep again used five warmups and 20 measured steps per schedule.

| Microbatches | 1F1B median | ZeroBubble median | ZeroBubble speedup |
|---:|---:|---:|---:|
| 4 | 161.27 ms | 144.83 ms | 1.113× |
| 8 | 259.44 ms | 255.61 ms | 1.015× |
| 16 | 452.54 ms | 482.38 ms | 0.938× |

The four-stage setup changed both pipeline depth and GPUs per stage. The within-layout comparisons measure the schedule effect. The comparison between the two layouts cannot isolate pipeline depth from intra-stage sharding.

[Four-stage raw results](a40-four-stage-timing-2026-12-19.json)

## 3. Original Alpa chooses the placement

This was the first GPU task in the inter-operator study. We requested **six automatic groups** of the traced forward graph and profiled candidate stage spans, device meshes, and logical sharding options. These six groups are inputs to stage construction, so they can be combined into fewer pipeline stages.

At **four microbatches**, original Alpa's inter-operator dynamic program selected four one-GPU stages with groups `[0] [1,2] [3,4] [5]`. We saved that exact placement and replayed both schedules on it. The two schedules matched on all 883 checked leaves.

| Same original Alpa placement | Median GPU step |
|---|---:|
| 1F1B | 156.52 ms |
| ZeroBubble | 139.02 ms |

This is the **11.18% measured latency reduction from changing the schedule on an Alpa-selected placement**. For the placement research, the control is the **139.02 ms original Alpa + ZeroBubble** case. Tuning the inter-operator optimizer asks whether a different placement makes the same ZeroBubble schedule faster.

[Original placement and timing archive](runpod-results/a40-original-dp-4-timing.tar.gz)

## 4. Tune one ZeroBubble cost formula, then measure its selected placements

The first tuning study kept the measured profiles and placement constraints fixed. It changed two coefficients in one objective, where $m$ is the microbatch count and $S$ is the stage count.

$$
J=m\max_i(F_i+B_i+W_i)
+\lambda\frac{S-1}{S}\sum_i\max(0,F_i+B_i-\alpha W_i).
$$

The **17** settings of $\alpha$ and $\lambda$ returned **four distinct alternatives** to the original placement. We GPU-timed **all four distinct alternatives**, rather than limiting the initial GPU sweep to the top two. Every replay passed the 883-leaf check. The two fastest measured candidates, `dp-03` and `dp-04`, were repeated alongside the original placement in reversed order, with 40 measured steps per case.

| GPU round | Original Alpa + ZeroBubble | dp-01 | dp-02 | dp-03 | dp-04 |
|---|---:|---:|---:|---:|---:|
| Initial sweep, 20 measured steps | 139.02 ms | 138.67 ms | 147.94 ms | 138.46 ms | 138.05 ms |
| Reverse-order confirmation, 40 measured steps | 137.31 ms | — | — | 138.24 ms | 137.85 ms |

`dp-04` was 0.70% faster initially and 0.39% slower in the repeat. It used 12.65% more peak allocated GPU memory than the control. We changed both run order and measurement count in the repeat, so it tests whether the initial lead persisted under a second protocol. It does not isolate run order as the cause. All four tuned alternatives still used four one-GPU stages.

[Per-setting and measured GPU results](runpod-results/a40-inter-operator-2026-12-19.json)

### How simulation screened placements before timing

1. **Profile candidate stages on the A40s.** Cache durations for forward work (F), input-gradient work (B), and weight-gradient work (W), along with original stage costs and memory bounds. These are measurements of candidate stages, not full training-step timings for every placement.
2. **Choose a placement with a cost model.** The dynamic program selects stage boundaries and meshes using the cached numbers and the original Alpa memory screen.
3. **Replay ZeroBubble on a simulated clock.** For each stage and microbatch, the simulator follows the integrated planner's task order. It starts a task once its stage is available and its dependencies are ready, adds the cached duration, and takes the last completion time as the predicted makespan. The primary replay used zero added inter-stage transfer latency and did not include the final optimizer update or runtime overhead.
4. **Time selected placements on GPUs.** The simulator guided the search. Actual GPU steps established whether each distinct selected placement was faster or slower. The synthetic studies used the same replay mechanism with generated phase durations instead of A40 profiles.

For example, `dp-04` replayed at **123.42 ms** in simulation and actually measured **138.05 ms** and **137.85 ms** in two rounds. Absolute simulated latency and measured GPU latency are separate quantities.

[Simulator](../benchmark/zero_bubble/evaluate.py) · [Measured profile archive](runpod-results/a40-original-dp-4-profiles.tar.gz)

## 5. Compare different cost formulas across the 420-placement pool

The next study kept the same six-group, four-A40, four-microbatch profiles. It enumerated every configuration allowed by that search space. All **20 two-stage, 240 three-stage, and 160 four-stage** placements passed the cached profile and memory screens. The cache contained 86 profiled stage candidates, which were combined into complete placements. The 420 placements were **replayed in simulation**. Passing the screens does not establish that all 420 would compile, fit, or pass numerical checks in an end-to-end GPU run.

We tried **112 settings across multiple formula families**, with 80 coarse proposals and 32 local proposals. They selected **12 distinct placements**. Every DP result matched the exhaustive minimum for its own objective. This checks that the DP optimizes the intended formula. It does not establish that the formula predicts the fastest GPU execution.

| Comparison | Best replay of a selected placement |
|---|---:|
| Original Alpa placement `p0334` + ZeroBubble | 125.781 ms |
| Earlier bubble penalty | 123.421 ms |
| Combined critical-path sum and peak, with stage-zero dependency cost `C0=F0` | 123.421 ms |
| Combined critical-path sum and peak, with `C0=F0+W0` | 125.781 ms |
| Split-aware bubble penalty | 125.781 ms |
| Position-weighted split-aware bubble penalty | 125.781 ms |
| Adjacent-stage imbalance | 125.869 ms |
| Top-3 schedule reranking, including the original placement | 123.421 ms |
| Full pool minimum, shared by four placements | 123.421 ms |

The best three-stage replay was 148.790 ms and the best two-stage replay was 191.396 ms. The earlier bubble formula and the combined critical-path formula with `C0=F0` reached the full-pool minimum. Counting the first stage's combined backward task in its critical-path cost with `C0=F0+W0` moved the best combined critical-path result back to the control score. Both conventions still count the combined backward in the stage's total workload. Correcting the separate bubble model so that the combined backward task received no credit as deferrable W changed 17 of 19 matched selections and moved its best replay back to the original boundaries. Separate synthetic held-out tests showed only small average changes.

Top-3 reranking matched the best analytical score and the full-pool minimum at 123.421 ms, yielding no additional simulated speedup. Single-family reranking chose `p0393`. Cross-family reranking chose `p0394`. The two placements share boundaries and physical and logical mesh shapes. Only `p0393` sets `force_batch_dim_to_mesh_dim=0` on the last one-GPU stage.

**Where original Alpa ranks.** By zero-transfer simulated makespan over the full pool, original placement `p0334` was **tied for 17th of 420**. Sixteen plans were strictly faster, and two plans including the control had the same score. A strict list sorted by time can put it 17th or 18th depending on tie-breaking, so it is in the **top 20**. The reranking pools include the original placement as a control, even when `K=1`, regardless of its global rank.

**Measured GPU follow-up.** One selected simulator winner, `p0394`, is the previously timed `dp-04`. The other selected winner, `p0393`, has the same stage boundaries and physical meshes and changes one logical sharding option on the last GPU. Against original Alpa + ZeroBubble, `p0393` was **0.84% faster** on the synchronized GPU timer initially and **0.06% slower** in reverse order. It used **12.65% more** peak allocated GPU memory in both rounds. [GPU follow-up and raw data](output.md#research-results--p0393-versus-original-alpa-on-four-a40s)

[Full pool](runpod-results/a40-feasible-placement-pool.json) · [Cost-model comparison and reranking pools](runpod-results/a40-objective-family-comparison.json) · [Synthetic held-out results](runpod-results/zb-objective-family-synthetic-holdout.json)
