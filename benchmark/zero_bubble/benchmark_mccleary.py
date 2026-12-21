"""Paired GPT training benchmark for a four-GPU Alpa cluster."""
from contextlib import nullcontext
from dataclasses import asdict
import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark/alpa"))


def gpu_query():
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,"
               "utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
    return [line.strip() for line in subprocess.check_output(
        command, text=True, timeout=15).splitlines() if line.strip()]


def preflight():
    import alpa
    import jax
    import ray
    from alpa.pipeline_parallel.schedules import pipeline_schedule
    gpus = gpu_query()
    if len(gpus) != 4:
        raise RuntimeError(f"Expected exactly four visible GPUs, found {len(gpus)}")
    models = set()
    for row in gpus:
        fields = [part.strip() for part in row.split(",")]
        supported = (("A100", 79000), ("A40", 45000))
        if len(fields) != 6 or not any(
                model in fields[1] and float(fields[2]) >= minimum
                for model, minimum in supported):
            raise RuntimeError(f"Expected an A100 80 GB or A40 48 GB GPU: {row}")
        models.add(fields[1])
    if len(models) != 1:
        raise RuntimeError(f"Expected four matching GPUs: {models}")
    if "zero_bubble" not in pipeline_schedule:
        raise RuntimeError("This Alpa checkout does not register zero_bubble")
    return dict(gpus=gpus, python=sys.version,
                alpa=getattr(alpa, "__version__", None),
                jax=jax.__version__, ray=ray.__version__,
                hostname=platform.node(),
                git_revision=subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT,
                    capture_output=True, text=True, check=False).stdout.strip(),
                git_dirty=bool(subprocess.run(
                    ["git", "status", "--porcelain"], cwd=ROOT,
                    capture_output=True, text=True, check=False).stdout.strip()))


def make_workload(args, placement):
    from benchmark_one_case_gpt_bert import (
        get_train_step, prepare_gpt_bert_input_and_model)
    from benchmark_parallel_utils import (
        BenchmarkCase, LoadSolutionParallelArgs, SearchParallelArgs,
        UniformParallelArgs, get_pipeshard_parallel_method)
    from suite_manual_gpt import gpt_specs

    if placement is not None:
        mode = "load_solution"
        parallel = LoadSolutionParallelArgs(
            True, False, placement["auto_layers"], **placement["stage_option"])
    elif args.auto_layers:
        mode = "search"
        parallel = SearchParallelArgs(True, False, args.auto_layers, {})
    else:
        mode = "uniform"
        parallel = UniformParallelArgs(
            True, False, 1, 4 // args.pipeline_stages, args.pipeline_stages, False)
    case = BenchmarkCase(args.microbatches * args.microbatch_size,
                         gpt_specs[args.model], args.microbatches, mode, parallel)
    method, remat, markers, stages = get_pipeshard_parallel_method(
        case, 4, pipeline_schedule=args.schedule)
    if mode == "search":
        method.stage_option.profile_fbw_costs = args.profile_fbw
        method.stage_option.cached_profile_result = args.cached_profile
    state, batch, key = prepare_gpt_bert_input_and_model(
        "gpt", case, add_manual_remat=remat,
        add_manual_layer_marker=markers,
        num_manual_pipeline_stages=stages, aval_train_state=False)
    return get_train_step(method), state, batch, key, case


def state_leaves(state):
    import jax
    import numpy as np
    # Include optimizer moments and master weights as well as model parameters.
    leaves, _ = jax.tree_flatten((state.params, state.opt_state))
    return [np.asarray(x) for x in leaves]


def numerical_check(train, executable, state, batch, key, directory, reference,
                    atol, rtol):
    import numpy as np
    state = train(state, batch, key)
    executable.sync()
    leaves = state_leaves(state)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = []
    max_abs_error = 0.
    for index, leaf in enumerate(leaves):
        name = directory / f"leaf_{index:05d}.npy"
        if reference is None:
            np.save(name, leaf)
        else:
            expected = np.load(reference / name.name, mmap_mode="r")
            if expected.shape != leaf.shape:
                raise ValueError(f"State leaf {index} shape differs")
            if not np.allclose(leaf, expected, atol=atol, rtol=rtol,
                               equal_nan=False):
                raise ValueError(f"State leaf {index} differs between schedules")
            if leaf.size:
                max_abs_error = max(max_abs_error, float(
                    np.max(np.abs(leaf.astype(np.float32) -
                                  expected.astype(np.float32)))))
        metadata.append(dict(shape=list(leaf.shape), dtype=str(leaf.dtype)))
    if reference is None:
        (directory / "leaves.json").write_text(json.dumps(metadata))
    elif metadata != json.loads((reference / "leaves.json").read_text()):
        raise ValueError("State leaf types or shapes differ")
    return dict(checked_leaves=len(leaves), max_abs_error=max_abs_error,
                atol=atol, rtol=rtol)


def schedule_slot_bubble(schedule):
    ticks = schedule.schedules
    # Exclude the final optimizer tick. Slots have variable GPU durations.
    pipeline = ticks[:-1]
    occupied = sum(task is not None for tick in pipeline for task in tick)
    return 1 - occupied / (len(pipeline) * schedule.num_mesh)


def sample_gpus(stop, samples):
    while not stop.wait(0.25):
        try:
            rows = gpu_query()
            samples.append([float(row.split(",")[-2]) for row in rows])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass


def run_child(args):
    import alpa
    from alpa.device_mesh import get_global_cluster, set_global_virtual_physical_mesh

    hardware = preflight()
    alpa.global_config.use_dummy_value_for_benchmarking = False
    alpa.global_config.pipeline_sync_for_timer = True
    alpa.init(cluster="ray")
    try:
        import ray
        resources = ray.cluster_resources()
        if resources.get("GPU", 0) < 4:
            raise RuntimeError(f"Ray exposes fewer than four GPUs: {resources}")
        hardware["ray_resources"] = resources
        mesh = get_global_cluster().get_virtual_physical_mesh(
            host_ids=[0], num_devices_per_host=4)
        set_global_virtual_physical_mesh(mesh)
        placement_file = Path(args.placement) if args.placement else None
        placement = (json.loads(placement_file.read_text())
                     if placement_file and placement_file.exists() else None)
        if placement_file and placement is None and (
                not args.auto_layers or args.schedule != "1f1b"):
            raise ValueError("Only original Alpa 1F1B can select a missing placement")
        if placement is not None and (
                placement["microbatches"], placement["microbatch_size"]) != (
                    args.microbatches, args.microbatch_size):
            raise ValueError("Placement microbatch configuration differs")
        if placement is not None and placement.get("model", "350M") != args.model:
            raise ValueError("Placement GPT preset differs from the requested model")
        train, state, batch, key, case = make_workload(args, placement)
        started = time.monotonic()
        executable = train.get_executable(state, batch, key)
        executable.sync()
        compile_seconds = time.monotonic() - started
        mesh_sizes = [mesh.num_devices for mesh in executable.mesh_group]
        stage_option = asdict(executable.pipeline_plan.manual_stage_option)
        if placement_file and placement is None:
            from alpa.pipeline_parallel import stage_profiling
            from alpa.timer import timers
            placement = dict(
                model=args.model, auto_layers=args.auto_layers, microbatches=args.microbatches,
                microbatch_size=args.microbatch_size, stage_option=stage_option,
                profile_cache=stage_profiling.last_compute_cost_file_name,
                dp_seconds=timers("stage-construction-dp").elapsed(),
                selection_compile_seconds=compile_seconds)
            placement_file.write_text(json.dumps(placement, indent=2))
        if placement and json.loads(json.dumps(stage_option)) != json.loads(
                json.dumps(placement["stage_option"])):
            raise RuntimeError("Compiled stage placement differs from saved placement")
        if executable.schedule.name != args.schedule or sum(mesh_sizes) != 4:
            raise RuntimeError("Compiled schedule or device count differs")
        if placement is None and mesh_sizes != [4 // args.pipeline_stages] * args.pipeline_stages:
            raise RuntimeError("Compiled fixed mesh sizes differ")
        # Compilation may happen in remote workers. Record per-stage plans
        # when exposed by the compiled executable.
        objectives = [getattr(getattr(stage, "stage_plan", None),
                              "auto_sharding_objective", None)
                      for stage in executable.stages]
        if max(mesh_sizes) > 1 and all(value is None for value in objectives):
            raise RuntimeError("No ILP objective was recorded in stage plans")
        result = dict(status="ok", hardware=hardware, model=args.model, schedule=args.schedule,
                      pipeline_stages=len(mesh_sizes),
                      gpus_per_stage=(mesh_sizes[0] if len(set(mesh_sizes)) == 1 else None),
                      mesh_sizes=mesh_sizes, placement=placement,
                      microbatches=args.microbatches,
                      microbatch_size=args.microbatch_size,
                      sequence_length=case.model_config.seq_len,
                      compilation_seconds=compile_seconds,
                      ilp_objectives=objectives,
                      schedule_slot_bubble_fraction=schedule_slot_bubble(
                          executable.schedule))
        if args.check:
            result["correctness"] = numerical_check(
                train, executable, state, batch, key, Path(args.check_dir),
                Path(args.reference) if args.reference else None,
                args.atol, args.rtol)
        else:
            for _ in range(args.warmup):
                state = train(state, batch, key)
                executable.sync()
            before = len(executable.get_execution_time_costs())
            executable.mesh_group.reset_memory_stats()
            samples, stop = [], threading.Event()
            sampler = threading.Thread(target=sample_gpus,
                                       args=(stop, samples), daemon=True)
            annotate = None
            if os.environ.get("ALPA_PROFILE_NVTX") == "1":
                from nvtx import annotate
            wall_times = []
            sampler.start()
            try:
                for step in range(args.steps):
                    label = f"alpa-step:{args.schedule}:{args.microbatches}:{step}"
                    started = time.monotonic()
                    with annotate(label) if annotate else nullcontext():
                        state = train(state, batch, key)
                        executable.sync()
                    wall_times.append(time.monotonic() - started)
            finally:
                stop.set()
                sampler.join(timeout=2)
            times = executable.get_execution_time_costs()[before:]
            if len(times) != args.steps or any(
                    not math.isfinite(float(t)) or float(t) <= 0 for t in times):
                raise RuntimeError("Missing or invalid synchronized GPU timings")
            median = statistics.median(times)
            mesh_times = executable.get_execution_time_costs(return_all_costs=True)
            result.update(warmup=args.warmup, steps=args.steps, step_seconds=times,
                          wall_step_seconds=wall_times,
                          compiled_stage_count=len(executable.stages),
                          mesh_step_seconds=[row[before:] for row in mesh_times],
                          median_step_seconds=median,
                          tokens_per_second=(case.batch_size *
                                             case.model_config.seq_len / median),
                          peak_gpu_bytes=executable.mesh_group.get_max_memory_allocated(),
                          peak_bytes_per_stage=executable.mesh_group.
                          get_max_memory_allocated_per_mesh(),
                          gpu_utilization_mean_percent=(
                              statistics.mean(x for row in samples for x in row)
                              if samples else None),
                          gpu_utilization_samples=len(samples))
        return result
    finally:
        alpa.shutdown()


def launch(args, schedule, microbatches, check_dir=None, reference=None,
           placement_dir=None, name_prefix=""):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = name_prefix + f"{'check' if check_dir else 'time'}-{schedule}-{microbatches}"
    target = output / f"{name}.json"
    command = [sys.executable, str(Path(__file__).resolve()), "--child",
               "--model", args.model,
               "--schedule", schedule, "--microbatches", str(microbatches),
               "--microbatch-size", str(args.microbatch_size),
               "--pipeline-stages", str(args.pipeline_stages),
               "--warmup", str(args.warmup), "--steps", str(args.steps),
               "--atol", str(args.atol), "--rtol", str(args.rtol),
               "--result", str(target)]
    placement_dir = placement_dir or args.placement_dir
    if args.auto_layers or placement_dir:
        directory = Path(placement_dir).resolve() if placement_dir else output
        command += ["--placement", str(directory / f"placement-{microbatches}.json")]
    if args.auto_layers:
        command += ["--auto-layers", str(args.auto_layers)]
    if args.profile_fbw:
        command += ["--profile-fbw"]
    if args.cached_profile:
        command += ["--cached-profile", str(Path(args.cached_profile).resolve())]
    if check_dir:
        command += ["--check", "--check-dir", str(check_dir)]
    if reference:
        command += ["--reference", str(reference)]
    print("Running", name, flush=True)
    completed = subprocess.run(command, cwd=output, timeout=args.timeout)
    report = json.loads(target.read_text()) if target.exists() else {
        "status": "failed", "error": f"Driver exit {completed.returncode}"}
    if completed.returncode or report["status"] != "ok":
        raise RuntimeError(f"{name} failed. See {target}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("350M", "760M"), default="350M")
    parser.add_argument("--microbatches", default="4,8,16")
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--pipeline-stages", type=int, choices=(2, 4), default=2)
    placement_mode = parser.add_mutually_exclusive_group()
    placement_mode.add_argument("--auto-layers", type=int)
    placement_mode.add_argument("--placement-dir")
    parser.add_argument("--reference-placement-dir")
    parser.add_argument("--zero-bubble-only", action="store_true")
    parser.add_argument("--placement", help=argparse.SUPPRESS)
    parser.add_argument("--profile-fbw", action="store_true")
    parser.add_argument("--cached-profile")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", default="results/mccleary-gpt350")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check-dir", help=argparse.SUPPRESS)
    parser.add_argument("--reference", help=argparse.SUPPRESS)
    parser.add_argument("--schedule", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        try:
            args.microbatches = int(args.microbatches)
            report = run_child(args)
        except Exception as error:
            traceback.print_exc()
            report = dict(status="failed", error=f"{type(error).__name__}: {error}")
        Path(args.result).write_text(json.dumps(report, indent=2, default=str))
        if report["status"] != "ok":
            sys.exit(1)
        return
    counts = [int(x) for x in args.microbatches.split(",")]
    if (not counts or any(x < 1 for x in counts) or
            min(args.microbatch_size, args.steps, args.timeout) < 1 or
            args.warmup < 1 or min(args.atol, args.rtol) < 0):
        parser.error("Invalid benchmark sizes or tolerances")
    if args.zero_bubble_only and not args.reference_placement_dir:
        parser.error("--zero-bubble-only requires --reference-placement-dir")
    if args.reference_placement_dir and not args.placement_dir:
        parser.error("--reference-placement-dir requires --placement-dir")
    if args.cached_profile and (not args.auto_layers or len(counts) != 1):
        parser.error("--cached-profile requires auto search for one microbatch count")
    if args.profile_fbw and not args.auto_layers:
        parser.error("--profile-fbw requires --auto-layers")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(config=vars(args), cases=[])
    try:
        with tempfile.TemporaryDirectory(prefix="alpa-check-", dir=output) as temp:
            baseline = Path(temp) / "baseline"
            if args.reference_placement_dir:
                launch(args, "1f1b", counts[0], check_dir=baseline,
                       placement_dir=args.reference_placement_dir, name_prefix="original-")
                if not args.zero_bubble_only:
                    launch(args, "1f1b", counts[0],
                           check_dir=Path(temp) / "candidate-1f1b", reference=baseline)
            else:
                launch(args, "1f1b", counts[0], check_dir=baseline)
            launch(args, "zero_bubble", counts[0],
                   check_dir=Path(temp) / "candidate", reference=baseline)
        for count in counts:
            base = None if args.zero_bubble_only else launch(args, "1f1b", count)
            candidate = launch(args, "zero_bubble", count)
            case = dict(microbatches=count, candidate=candidate)
            if base is not None:
                case.update(baseline=base,
                            speedup=base["median_step_seconds"] /
                            candidate["median_step_seconds"])
            summary["cases"].append(case)
            (output / "summary.json").write_text(
                json.dumps(summary, indent=2, default=str))
    except Exception as error:
        summary["error"] = str(error)
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str))
        raise
    print(json.dumps([dict(microbatches=x["microbatches"],
                           speedup=x.get("speedup")) for x in summary["cases"]],
                     indent=2))


if __name__ == "__main__":
    main()
