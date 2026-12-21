"""Screen and validate the four-A40 GPT-760M joint ZeroBubble comparison."""
import argparse
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import statistics
import time

from benchmark_mccleary import numerical_check, preflight as gpu_preflight
from evaluate import simulate_stages
from joint_gpu_pilot import write


GROUPS = 12
BATCHES = 4
BUDGET = 128
BASELINE = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]


def shortlist(snapshot):
    placement = snapshot["placement"]
    expected = {"model": "760M", "auto_layers": GROUPS, "microbatches": BATCHES,
                "microbatch_size": 1}
    if any(placement.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the archived twelve-group GPT-760M profile")
    base = placement["stage_option"]
    if base["forward_stage_layer_ids"] != BASELINE:
        raise ValueError("The archived Alpa placement does not match the GPT-760M control")
    singleton = [[1, 1]] * 4
    if any(base[k] != singleton for k in ("submesh_physical_shapes", "submesh_logical_shapes")):
        raise ValueError("Expected four one-GPU stages")
    mesh = snapshot["shapes"].index([1, 1])
    flags = base["submesh_autosharding_option_dicts"]
    configs = [snapshot["configs"][mesh].index([[1, 1], options]) for options in flags]
    profiles = {tuple(row["stage"]): row for row in snapshot["profiles"]}
    ranked = []
    for cuts in combinations(range(1, GROUPS), 3):
        spans = tuple(zip((0, *cuts), (*cuts, GROUPS)))
        rows = [profiles.get((start, end, mesh, config))
                for (start, end), config in zip(spans, configs)]
        if any(row is None or row["limit"] < 3 - i or
               any(t is None or not math.isfinite(t) or t < 0 for t in row["phases"])
               for i, row in enumerate(rows)):
            continue
        phases = [row["phases"] for row in rows]
        metrics, _ = simulate_stages(phases, BATCHES, 0, True, integrated=True)
        groups = [list(range(start, end)) for start, end in spans]
        name = "original" if groups == BASELINE else "split-" + "-".join(map(str, cuts))
        ranked.append(dict(id=name, stage_option=dict(base, forward_stage_layer_ids=groups),
                           phases=phases, limits=[row["limit"] for row in rows],
                           archived_replay_seconds=metrics["time"]))
    ranked.sort(key=lambda row: (row["archived_replay_seconds"], row["id"]))
    original = next(row for row in ranked if row["id"] == "original")
    alternatives = [row for row in ranked if row["id"] != "original"][:3]
    if len(alternatives) != 3:
        raise ValueError("The archived profile screen has fewer than three alternatives")
    return {"screened_splits": len(ranked), "candidates": [original, *alternatives]}


def make_workload(stage_option, mesh, *, abstract=None, order=None):
    from benchmark_one_case_gpt_bert import get_train_step, prepare_gpt_bert_input_and_model
    from benchmark_parallel_utils import (BenchmarkCase, get_pipeshard_parallel_method,
                                          LoadSolutionParallelArgs)
    from suite_manual_gpt import gpt_specs

    args = LoadSolutionParallelArgs(True, False, GROUPS, **stage_option)
    case = BenchmarkCase(BATCHES, gpt_specs["760M"], BATCHES, "load_solution", args)
    if case.model_config.seq_len != 1024:
        raise ValueError("Expected GPT-760M sequence length 1024")
    method, remat, markers, stages = get_pipeshard_parallel_method(
        case, 4, pipeline_schedule="zero_bubble")
    method.devices = mesh
    method.stage_option.zero_bubble_order = order
    inputs = None
    if abstract is not None:
        inputs = prepare_gpt_bert_input_and_model(
            "gpt", case, add_manual_remat=remat, add_manual_layer_marker=markers,
            num_manual_pipeline_stages=stages, aval_train_state=abstract)
    return get_train_step(method), inputs


def preflight(screen):
    from unittest.mock import patch

    from alpa import ManualStageOption
    from alpa import api
    from alpa.device_mesh import VirtualPhysicalMesh
    from alpa.pipeline_parallel import compile_executable as compiler
    from alpa.pipeline_parallel.schedules import create_pipeline_schedule
    from alpa.pipeline_parallel.zb_joint import build_problem, select_compiler_pair, UnsupportedGraph
    from alpa.pipeline_parallel.zero_bubble import schedule_tasks

    class GraphInspected(Exception):
        pass

    rows = screen["candidates"]
    mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 4)
    # The local CPU wheel lacks Alpa's GPU XLA passes. This gate stops before
    # those passes and checks the real graph and order through the scheduler.
    with patch.object(api, "check_alpa_jaxlib_version"):
        train, inputs = make_workload(rows[0]["stage_option"], mesh, abstract=True)
    report = dict(screen, graph_checks={})

    def inspect(micro, full, size, donation, batch, virtual_mesh, batches, schedule,
                as_option, *unused):
        pipelines, problems = {}, {}
        for row in rows:
            name = row["id"]
            try:
                pipeline = compiler._prepare_pipeline(
                    micro, full, size, donation, virtual_mesh, batches, schedule, as_option,
                    ManualStageOption(**row["stage_option"]), joint_graph=True)
                updates = [(sid, i, 0) for sid, i in pipeline.apply_grad_placement.items()]
                problems[name] = build_problem(
                    name, row["phases"], batches, [(0, 0)] * 3, schedule_tasks,
                    dependency=pipeline.dependency, updates=updates)
            except (UnsupportedGraph, compiler.UnsplittableStage) as exc:
                report["graph_checks"][name] = {"supported": False, "reason": str(exc)}
                continue
            pipelines[name] = pipeline
            report["graph_checks"][name] = {
                "supported": True, "updates": [[int(sid), int(i)] for sid, i, _ in updates],
                "dependency": [[int(edge) for edge in stage] for stage in pipeline.dependency],
            }
        if len(problems) == len(rows):
            winner = select_compiler_pair(problems, BUDGET)
            pipeline = pipelines[winner.placement]
            emitted = create_pipeline_schedule(
                schedule, pipeline.dependency, pipeline.meshes, pipeline.apply_grad_placement,
                batches, joint_order=winner.order)
            if emitted.joint_order != winner.order:
                raise RuntimeError("Compiler did not emit the selected order")
            report["cpu_witness"] = {"placement": winner.placement, "order": winner.order,
                                     "modeled_seconds": winner.execution.time}
        raise GraphInspected

    # Use the real GPT tracing path and stop before XLA sharding or GPU workers.
    with patch.object(compiler, "compile_pipeshard_executable_internal", side_effect=inspect):
        try:
            train.get_executable(*inputs)
        except GraphInspected:
            return report
    raise RuntimeError("GPT graph inspection did not run")


def compile_arm(train, inputs, mesh, placement, order=None):
    from dataclasses import asdict

    started = time.monotonic()
    executable = train.get_executable(*inputs)
    executable.sync()
    actual = asdict(executable.pipeline_plan.manual_stage_option)
    emitted_order = actual.pop("zero_bubble_order")
    if (json.loads(json.dumps(actual)) != placement or emitted_order != order
            or executable.schedule.joint_order != order
            or executable.mesh_group is not mesh.launched_physical_mesh_group
            or [m.num_devices for m in executable.mesh_group] != [1] * 4):
        raise RuntimeError("Compiled placement, task order, or GPU workers differ from the plan")
    return executable, time.monotonic() - started


def profile_arm(executable, graph):
    import ray
    from alpa.pipeline_parallel.zb_joint import stage_labels

    labels = stage_labels(4)
    expected_updates = dict(graph["updates"])
    if executable.schedule.apply_grad_placement != expected_updates:
        raise RuntimeError("GPU optimizer placement differs from the validated GPT graph")
    if len(executable.executable_uuids) != len(labels) + len(expected_updates):
        raise RuntimeError("GPU executable stages differ from the validated GPT graph")
    # Serialize stage profiling so two stages on the same GPU cannot interfere.
    samples = []
    for stage, uuid in enumerate(executable.executable_uuids):
        index, = executable.schedule.stage_placement(stage)
        worker, = executable.mesh_group[index].workers
        row = ray.get(worker.profile_executable_with_dummy_inputs.remote(
            uuid, skip_grad_sync=False))
        row = [float(t) for t in row]
        if not row or any(not math.isfinite(t) or t <= 0 for t in row):
            raise RuntimeError(f"Invalid GPU phase profile for stage {stage}")
        samples.append(row)
    phases = [dict(F=0, B=0, W=0) for _ in range(4)]
    for (index, phase), times in zip(labels, samples):
        phases[index]["W" if phase == "BW" else phase] = statistics.mean(times)
    tail = {stage: statistics.mean(samples[stage]) for stage in expected_updates}
    return dict(samples=samples, phases=[[row[k] for k in ("F", "B", "W")] for row in phases],
                optimizer_seconds=tail)


def measure_arm(train, executable, inputs):
    state, batch, key = inputs
    for _ in range(20):
        state = train(state, batch, key)
        executable.sync()
    executable.mesh_group.reset_memory_stats()
    before = len(executable.get_execution_time_costs())
    wall = []
    for _ in range(100):
        started = time.perf_counter()
        state = train(state, batch, key)
        executable.sync()
        wall.append(time.perf_counter() - started)
    gpu = executable.get_execution_time_costs()[before:]
    if len(gpu) != 100 or any(not math.isfinite(t) or t <= 0 for t in gpu):
        raise RuntimeError("Expected 100 finite synchronized GPU durations")
    return dict(step_seconds=gpu, wall_step_seconds=wall,
                peak_bytes_per_stage=executable.mesh_group.get_max_memory_allocated_per_mesh())


def paired_results(blocks, equivalents):
    comparisons = {}
    for label, control, challenger in (("placement", "A", "B"), ("order", "B", "C"),
                                       ("hybrid", "A", "C")):
        control, challenger = equivalents[control], equivalents[challenger]
        if control == challenger:
            comparisons[label] = {"identical": True}
            continue
        metrics = {}
        for field in ("wall_step_seconds", "step_seconds", "peak_bytes_per_stage"):
            aggregate = max if field == "peak_bytes_per_stage" else statistics.median
            gains = [1 - aggregate(b["arms"][challenger][field]) /
                     aggregate(b["arms"][control][field]) for b in blocks]
            metrics[field] = dict(gains=gains, median_gain=statistics.median(gains),
                                  wins=sum(x > 0 for x in gains))
        wall = metrics["wall_step_seconds"]
        comparisons[label] = dict(metrics, meets_threshold=(
            wall["median_gain"] >= .03 and wall["wins"] >= 5))
    return comparisons


def run_gpu(checked, output):
    import tempfile
    import alpa
    import jax
    import ray
    from alpa.device_mesh import get_global_cluster
    from alpa.pipeline_parallel.zb_joint import build_problem, select_compiler_pair, stage_labels
    from alpa.pipeline_parallel.zero_bubble import schedule_tasks

    rows = {row["id"]: row for row in checked["candidates"]}
    hardware = gpu_preflight()
    if any("NVIDIA A40" not in device for device in hardware["gpus"]):
        raise RuntimeError("This benchmark requires exactly four A40s")
    alpa.global_config.use_dummy_value_for_benchmarking = False
    alpa.global_config.pipeline_sync_for_timer = True
    alpa.init(cluster="ray")

    def benchmark():
        if ray.cluster_resources().get("GPU") != 4:
            raise RuntimeError("Expected exactly four Ray GPUs")
        mesh = get_global_cluster().get_virtual_physical_mesh(host_ids=[0], num_devices_per_host=4)
        inputs = None
        profiles, problems, compiled = {}, {}, {}
        for name, row in rows.items():
            train, prepared = make_workload(
                row["stage_option"], mesh, abstract=False if inputs is None else None)
            if prepared is not None:
                inputs = prepared
            executable, seconds = compile_arm(train, inputs, mesh, row["stage_option"])
            graph = checked["graph_checks"][name]
            profile = profile_arm(executable, graph)
            profiles[name] = dict(profile, compile_seconds=seconds)
            write(output / "profiles.json", profiles)
            problems[name] = build_problem(
                name, profile["phases"], BATCHES, [(0, 0)] * 3, schedule_tasks,
                dependency=graph["dependency"], updates=[
                    (sid, i, profile["optimizer_seconds"][sid]) for sid, i in graph["updates"]])
            compiled[name] = train, executable
            print(f"Profiled {name}", flush=True)
        winner = select_compiler_pair(problems, BUDGET)
        selected = rows[winner.placement]["stage_option"]
        write(output / "selected.json", dict(
            id=winner.placement, stage_option=selected, order=winner.order,
            modeled_seconds=winner.execution.time, transfer_seconds=0, budget=BUDGET))
        print(f"Selected {winner.placement}", flush=True)

        equivalents = {"A": "A", "B": "B", "C": "C"}
        arms = {"A": compiled["original"]}
        if winner.placement == "original":
            equivalents["B"] = "A"
        else:
            arms["B"] = compiled[winner.placement]
        stock_schedule = arms[equivalents["B"]][1].schedule
        labels = stage_labels(4)
        stock_order = tuple(tuple((*labels[sid], batch) for tick in stock_schedule.schedules
                                  if tick[i] is not None for batch, sid in (tick[i],)
                                  if sid < len(labels)) for i in range(4))
        dependency = checked["graph_checks"][winner.placement]["dependency"]
        stock_dependency = [[int(edge) for edge in stage] for stage in stock_schedule.dependency]
        if winner.order == stock_order and dependency == stock_dependency:
            equivalents["C"] = equivalents["B"]
        else:
            train, _ = make_workload(selected, mesh, order=winner.order)
            executable, _ = compile_arm(train, inputs, mesh, selected, winner.order)
            arms["C"] = train, executable

        def reset():
            state, batch, key = inputs
            return jax.tree_map(lambda x: x.copy(), state), batch, key

        checks = {}
        with tempfile.TemporaryDirectory(prefix="gpt760-joint-reference-", dir=output) as tmp:
            directory = Path(tmp)
            for name, (train, executable) in arms.items():
                reference = directory / "A" if name != "A" else None
                checks[name] = numerical_check(train, executable, *reset(), directory / name,
                                               reference, 1e-2, 1e-2)
                if checks[name]["checked_leaves"] != 883:
                    raise RuntimeError("GPT numerical check did not cover all 883 leaves")
                write(output / "correctness.json", checks)
                executable.sync()
        if len(arms) == 3:
            orders = list(permutations(arms))
        elif len(arms) == 2:
            orders = list(permutations(arms)) * 3
        else:
            orders = [("A",)]
        blocks = []
        result = dict(hardware=hardware, model="760M", groups=GROUPS,
                      microbatches=BATCHES, microbatch_size=1, sequence_length=1024,
                      warmups=20, steps=100, equivalents=equivalents, checks=checks, blocks=blocks)
        for order in orders:
            block = dict(order=order, arms={})
            for name in order:
                train, executable = arms[name]
                block["arms"][name] = measure_arm(train, executable, reset())
            blocks.append(block)
            write(output / "balanced.json", result)
            print(f"Completed block {len(blocks)}: {' '.join(order)}", flush=True)
        result["comparisons"] = paired_results(blocks, equivalents)
        write(output / "balanced.json", result)

    try:
        benchmark()
    finally:
        alpa.clear_executable_cache()
        alpa.shutdown()
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--gpu-output", type=Path)
    args = parser.parse_args()
    screen = shortlist(json.loads(args.snapshot.read_text()))
    if args.gpu_output is not None:
        checked = json.loads(args.report.read_text())
        if ("cpu_witness" not in checked or any(checked[k] != v for k, v in screen.items())):
            raise SystemExit("Missing or mismatched CPU graph preflight")
        args.gpu_output.mkdir(parents=True, exist_ok=True)
        run_gpu(checked, args.gpu_output)
        return
    report = preflight(screen)
    write(args.report, report)
    if "cpu_witness" not in report:
        raise SystemExit("GPT-760M did not pass the joint-order graph preflight")


if __name__ == "__main__":
    main()
