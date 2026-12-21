"""Two-cut GPU pilot for the opt-in joint ZeroBubble compiler."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/pipeline_parallel"))

BATCHES = 4
CUTS = {"A": [[0], [1, 2]], "B": [[0, 1], [2]]}
SHAPES = ((6, 11), (11, 4), (11, 4), (4, 3), (4, 3)) * 2 + ((32, 6),)
LOOSE_CAP = (1 << 34,) * 2
SMOKE_CAP = (5016, 3712)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def manual(cut):
    from alpa import ManualStageOption
    return ManualStageOption(CUTS[cut], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])


def freeze_order(order):
    return tuple(tuple(map(tuple, stage)) for stage in order)


def reference_update(inputs):
    """Full-batch loss and momentum update without compiler pipeline markers."""
    w0, w1, w2, w3, w4 = params = inputs[:5]
    momentum = inputs[5:10]
    data = inputs[-1]
    wide = data @ w0
    p, q = np.tanh(wide), np.cos(wide)
    narrow = p @ w1 + q @ w2
    r, s = np.tanh(narrow), np.cos(narrow)
    prediction = r @ w3 + s @ w4
    dy = prediction * (2 / prediction.size)
    dn = (dy @ w3.T) * (1 - r**2) - (dy @ w4.T) * np.sin(narrow)
    dw = (dn @ w1.T) * (1 - p**2) - (dn @ w2.T) * np.sin(wide)
    gradients = (data.T @ dw, p.T @ dn, q.T @ dn, r.T @ dy, s.T @ dy)
    state = tuple(.8 * old + grad for old, grad in zip(momentum, gradients))
    return tuple(p - .1 * value for p, value in zip(params, state)) + state


def stage_profile(executable, schedule):
    import ray

    handles = []
    for stage, uuid in enumerate(executable.executable_uuids):
        mesh, = executable.schedule.stage_placement(stage)
        worker, = executable.mesh_group[mesh].workers
        handles.append(worker.profile_executable_with_dummy_inputs.remote(
            uuid, skip_grad_sync=False))
    times = []
    for stage, samples in enumerate(ray.get(handles)):
        seconds = float(np.mean(samples))
        if not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError(f"Invalid GPU stage profile {stage}: {seconds}")
        times.append(seconds)
    updates = {int(stage): int(mesh)
               for stage, mesh in executable.schedule.apply_grad_placement.items()}
    compute = 5 if schedule == "zero_bubble" else 4
    if len(times) != compute + len(updates) or set(updates) != set(range(compute, len(times))):
        raise RuntimeError("Unexpected compute and optimizer stage layout")
    row = dict(stage_seconds=times, updates=updates,
               dependency=np.asarray(executable.schedule.dependency, dtype=int).tolist())
    if schedule == "zero_bubble":
        row["phase_seconds"] = ((times[0], 0, times[4]), (times[1], times[2], times[3]))
        tail = [0.0, 0.0]
        for stage, mesh in updates.items():
            tail[mesh] = times[stage]
        row["update_seconds"] = tail
    else:
        row["combined_seconds"] = (times[0] + times[3], times[1] + times[2])
    return row


def candidates(output, smoke):
    from alpa import JointZeroBubbleCandidate, JointZeroBubbleStageOption

    rows = []
    for cut in CUTS:
        if smoke:
            # The CPU witness is a legality check only. Never use it for timing.
            phases = ((10e-6, 0, 4e-6), (8e-6, 5e-6, 6e-6))
            tails = (2e-6, 2e-6)
        else:
            profile = read(output / f"profile-{cut}-zero_bubble.json")
            phases, tails = profile["phase_seconds"], profile["update_seconds"]
        rows.append(JointZeroBubbleCandidate(cut, manual(cut), phases, (1, 0),
                                             update_seconds=tails))
    return JointZeroBubbleStageOption(rows, 64, SMOKE_CAP if smoke else LOOSE_CAP,
                                      estimate_singleton_memory=True,
                                      seed_low_memory_orders=True)


def run_gpu(args):
    import alpa
    import jax
    import ray
    from alpa.device_mesh import get_global_cluster
    from study_joint_cpu_branched_cut_switch import update

    jax.config.update("jax_default_matmul_precision", "float32")
    scale = args.scale
    rng = np.random.default_rng(32511)
    inputs = tuple(rng.normal(0, 0.2 / math.sqrt(scale), tuple(n * scale for n in shape))
                   .astype(np.float32) for shape in SHAPES)
    if args.mode == "pick":
        option = candidates(args.output, scale == 1)
    elif args.order:
        option = replace(manual(args.cut), zero_bubble_order=freeze_order(read(args.order)["order"]))
    else:
        option = manual(args.cut)

    alpa.global_config.use_dummy_value_for_benchmarking = False
    alpa.global_config.pipeline_sync_for_timer = True
    alpa.init(cluster="ray")
    try:
        if ray.cluster_resources().get("GPU") != 2:
            raise RuntimeError("The pilot Ray head must expose exactly two GPUs")
        mesh = get_global_cluster().get_virtual_physical_mesh(host_ids=[0], num_devices_per_host=2)
        method = alpa.PipeshardParallel(devices=mesh, num_micro_batches=BATCHES,
                                        layer_option="manual", stage_option=option,
                                        pipeline_schedule=args.schedule)
        train = alpa.parallelize(update, method=method, static_argnums=(),
                                 donate_argnums=(0, 2, 4, 6, 8), batch_argnums=(10,))
        started = time.monotonic()
        executable = train.get_executable(*inputs)
        executable.sync()
        placement = executable.pipeline_plan.manual_stage_option
        cut = next(k for k, groups in CUTS.items() if placement.forward_stage_layer_ids == groups)
        if len(executable.mesh_group) != 2 or any(m.num_devices != 1 for m in executable.mesh_group):
            raise RuntimeError("Expected two one-GPU stages")
        actual_order = getattr(executable.schedule, "joint_order", None)
        if actual_order != placement.zero_bubble_order or (args.mode == "pick" and actual_order is None):
            raise RuntimeError("Compiler did not emit the requested task order")
        row = dict(cut=cut, order=actual_order, schedule=args.schedule, scale=scale,
                   compile_seconds=time.monotonic() - started,
                   revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                    cwd=ROOT, text=True).strip())
        if args.mode == "profile":
            row.update(stage_profile(executable, args.schedule))
        else:
            reference = reference_update(inputs)
            actual = train(*inputs)
            executable.sync()
            if len(actual) != len(reference):
                raise RuntimeError("Numerical outputs do not match the reference structure")
            errors = []
            for value, expected in zip(actual, reference):
                value, expected = np.asarray(value), np.asarray(expected)
                np.testing.assert_allclose(value, expected, rtol=2e-4, atol=2e-6)
                errors.append(float(np.max(np.abs(value - expected))))
            row.update(checked_leaves=len(errors), max_abs_error=max(errors))
            if args.mode == "time":
                for _ in range(5):
                    actual = train(*actual, inputs[-1])
                    executable.sync()
                executable.mesh_group.reset_memory_stats()
                before = len(executable.get_execution_time_costs())
                wall = []
                for _ in range(40):
                    start = time.perf_counter()
                    actual = train(*actual, inputs[-1])
                    executable.sync()
                    wall.append(time.perf_counter() - start)
                gpu = list(executable.get_execution_time_costs()[before:])
                if len(gpu) != 40 or not all(math.isfinite(t) and t > 0 for t in gpu):
                    raise RuntimeError("Expected 40 finite synchronized GPU durations")
                row.update(step_seconds=gpu, wall_step_seconds=wall,
                           median_step_seconds=statistics.median(gpu),
                           median_wall_seconds=statistics.median(wall),
                           peak_gpu_bytes=executable.mesh_group.get_max_memory_allocated(),
                           peak_bytes_per_mesh=executable.mesh_group.get_max_memory_allocated_per_mesh())
        write(args.result, row)
    finally:
        alpa.shutdown()


def assess(output, result):
    from itertools import product
    from alpa.pipeline_parallel.zb_joint import InvalidOrder, build_problem, evaluate
    from alpa.pipeline_parallel.zero_bubble import schedule_tasks
    from zb_joint_reference import local_orders

    stock_cost, replay, minima, counts = {}, {}, {}, {}
    picked = read(output / "picked.json")
    picked_time = None
    for cut in CUTS:
        baseline = read(output / f"profile-{cut}-1f1b.json")["combined_seconds"]
        stock_cost[cut] = sum(baseline) + (BATCHES - 1) * max(baseline)
        profile = read(output / f"profile-{cut}-zero_bubble.json")
        updates = [(int(stage), mesh, profile["update_seconds"][mesh])
                   for stage, mesh in profile["updates"].items()]
        problem = build_problem(cut, profile["phase_seconds"], BATCHES, ((0, 0),),
                                schedule_tasks, dependency=profile["dependency"], updates=updates)
        replay[cut] = evaluate(problem, problem.existing_order).time
        times = []
        for order in product(*(tuple(local_orders(mesh, BATCHES, 2)) for mesh in range(2))):
            try:
                times.append(evaluate(problem, order).time)
            except InvalidOrder:
                continue
        counts[cut], minima[cut] = len(times), min(times)
        if picked["cut"] == cut:
            picked_time = evaluate(problem, freeze_order(picked["order"])).time
    control = min(stock_cost, key=lambda cut: (stock_cost[cut], cut))
    gain = 1 - picked_time / replay[control]
    write(result, dict(control=control, picked=picked["cut"], original_objective=stock_cost,
                       fixed_order_seconds=replay, joint_seconds=picked_time,
                       exhaustive_seconds=minima, legal_orders=counts, predicted_gain=gain,
                       transfer_seconds=0, go=gain >= 0.05))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "profile", "pick", "assess", "time"))
    parser.add_argument("output", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--cut", choices=tuple(CUTS), default="A")
    parser.add_argument("--schedule", choices=("1f1b", "zero_bubble"), default="zero_bubble")
    parser.add_argument("--scale", type=int, choices=(1, 128), default=128)
    parser.add_argument("--order", type=Path)
    args = parser.parse_args()
    if args.mode == "assess":
        assess(args.output, args.result)
    else:
        run_gpu(args)
