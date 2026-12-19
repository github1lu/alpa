"""Hill-climb a saved Alpa placement using cached, GPU-profiled stage costs."""
import argparse
from collections import namedtuple
from functools import lru_cache
from itertools import combinations, product
import json
import math
from pathlib import Path
from time import monotonic

from evaluate import simulate_stages

Stage = namedtuple("Stage", "start end mesh config")
FIELDS = ("forward", "backward", "weight")


def stage_option(plan, shapes, configs):
    return dict(
        forward_stage_layer_ids=[list(range(s.start, s.end)) for s in plan],
        submesh_physical_shapes=[shapes[s.mesh] for s in plan],
        submesh_logical_shapes=[configs[s.mesh][s.config][0] for s in plan],
        submesh_autosharding_option_dicts=[configs[s.mesh][s.config][1] for s in plan])


def neighbors(plan, config_counts, radius):
    for i, stage in enumerate(plan):
        for config in range(config_counts[stage.mesh]):
            if config != stage.config:
                yield plan[:i] + (stage._replace(config=config),) + plan[i + 1:]
    for i, (left, right) in enumerate(zip(plan, plan[1:])):
        for cut in range(max(left.start + 1, left.end - radius),
                         min(right.end, left.end + radius + 1)):
            if cut != left.end:
                yield plan[:i] + (left._replace(end=cut), right._replace(start=cut)) + plan[i + 2:]


def climb(start, score, config_counts, radius):
    plan = start
    path = [plan]
    while True:
        best = min(neighbors(plan, config_counts, radius), key=score, default=plan)
        if score(best) >= score(plan):
            return path
        path.append(best)
        plan = best


def exhaustive(start, config_counts):
    """Enumerate the fixed sequence of physical meshes for small workloads."""
    configs = [range(config_counts[s.mesh]) for s in start]
    for cuts in combinations(range(1, start[-1].end), len(start) - 1):
        bounds = (0,) + cuts + (start[-1].end,)
        for selected in product(*configs):
            yield tuple(Stage(begin, end, stage.mesh, config)
                        for begin, end, stage, config in zip(
                            bounds, bounds[1:], start, selected))


def read_profiles(directory, placement):
    import numpy as np
    from alpa import AutoStageOption
    from alpa.device_mesh import VirtualPhysicalMesh
    from alpa.pipeline_parallel.stage_construction import (
        get_all_submesh_autosharding_config_choices, get_submesh_choices)
    from alpa.pipeline_parallel.stage_profiling import (
        get_phase_costs, interpret_profile_result_training_2d)

    # Reproduce the four-GPU, single-host benchmark's default search space.
    options = AutoStageOption()
    mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 4)
    shapes = list(get_submesh_choices(1, 4, options.submesh_physical_shape_space))
    configs = get_all_submesh_autosharding_config_choices(
        mesh, shapes, options.submesh_logical_shape_space, placement["microbatch_size"])
    dims = placement["auto_layers"], len(shapes), len(configs[0])
    configs = [[(list(entry[0].shape), entry[1]) for entry in row
                if entry is not None] for row in configs]
    cache = np.load(directory / placement["profile_cache"], allow_pickle=True).item()
    overall, limits = interpret_profile_result_training_2d(cache, *dims)
    return list(map(list, shapes)), configs, overall, limits, get_phase_costs(
        cache, overall.shape, options.layer_profile_mode)


def run(args):
    started = monotonic()
    placement = json.loads(args.baseline.read_text())
    shapes, configs, overall, limits, phases = read_profiles(args.baseline.parent, placement)
    options = placement["stage_option"]
    start = tuple(
        Stage(layers[0], layers[-1] + 1, mesh, configs[mesh].index((logical, sharding)))
        for layers, physical, logical, sharding in zip(
            options["forward_stage_layer_ids"], options["submesh_physical_shapes"],
            options["submesh_logical_shapes"], options["submesh_autosharding_option_dicts"])
        for mesh in [shapes.index(physical)])
    batches = placement["microbatches"]
    config_counts = list(map(len, configs))

    @lru_cache(None)
    def evaluate(plan):
        costs = []
        alpa_costs = []
        for i, (begin, end, mesh, config) in enumerate(plan):
            index = begin, end - 1, mesh, config
            total = float(overall[index])
            cost = tuple(float(table[index]) for table in phases)
            if (limits[index] < len(plan) - 1 - i or not math.isfinite(total)
                    or any(not math.isfinite(value) or value < 0 for value in cost)):
                return None
            costs.append(cost)
            alpa_costs.append(total)
        metrics, _ = simulate_stages(costs, batches, args.transfer, True, integrated=True)
        return dict(predicted_zero_bubble_seconds=metrics["time"],
                    predicted_alpa_seconds=sum(alpa_costs) + (batches - 1) * max(alpa_costs),
                    modeled_bubble_fraction=metrics["bubble"],
                    peak_live_batches=metrics["peak_live_batches"],
                    stage_phase_seconds=[dict(zip(FIELDS, cost)) for cost in costs])

    def score(plan):
        metrics = evaluate(plan)
        return metrics["predicted_zero_bubble_seconds"] if metrics else math.inf

    if not math.isfinite(score(start)):
        raise ValueError("Baseline lacks a feasible F/B/W profile")
    report = dict(baseline=str(args.baseline), microbatches=batches,
                  transfer_seconds=args.transfer, experiments=[])
    best = start
    for radius in (1, 2):
        before = evaluate.cache_info().misses
        path = climb(start, score, config_counts, radius)
        report["experiments"].append(dict(
            method=f"hill_climb_radius_{radius}", path=path,
            newly_evaluated=evaluate.cache_info().misses - before,
            result=evaluate(path[-1])))
        best = min(best, path[-1], key=score)
    if args.exhaustive:
        before = evaluate.cache_info().misses
        optimum = min(exhaustive(start, config_counts), key=score)
        report["experiments"].append(dict(
            method="exhaustive_fixed_meshes", placement=optimum,
            newly_evaluated=evaluate.cache_info().misses - before,
            result=evaluate(optimum)))
    report.update(original=evaluate(start), selected=evaluate(best),
                  original_stage_option=options, selected_stage_option=stage_option(best, shapes, configs),
                  candidates_evaluated=evaluate.cache_info().misses,
                  elapsed_seconds=monotonic() - started)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "search.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if best != start:
        candidate = dict(placement, stage_option=report["selected_stage_option"],
                         selection="profiled_hill_climb")
        (args.output / args.baseline.name).write_text(json.dumps(candidate, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Original benchmark placement JSON")
    parser.add_argument("output", type=Path, help="New results/placement directory")
    parser.add_argument("--transfer", type=float, default=0.)
    parser.add_argument("--exhaustive", action="store_true",
                        help="Validate hill climbing against every fixed-mesh plan")
    args = parser.parse_args()
    if not math.isfinite(args.transfer) or args.transfer < 0:
        parser.error("--transfer must be finite and nonnegative")
    run(args)


if __name__ == "__main__":
    main()
