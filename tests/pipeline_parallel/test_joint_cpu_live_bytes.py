"""Cross-check modeled logical storage derived from real emitted instructions."""
from collections import defaultdict
from math import prod
import unittest

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (JointZeroBubbleCandidate, JointZeroBubbleStageOption, ManualLayerOption,
                  ManualStageOption)
from alpa.pipeline_parallel import runtime_emitter
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from benchmark.zero_bubble.memory_ledger import Event, replay
from test_joint_cpu_numerical import compile_case, interpret
from test_joint_cpu_optimizer_state import momentum_step


def logical_bytes(config, arguments, *, owners=None):
    """Replay singleton worker storage from static shapes and UUID metadata."""
    op = runtime_emitter.PipelineInstType
    stage_execs = dict(zip(config.executable_uuids, config.xla_stages))
    steps = {}
    peaks = {}
    for worker, stream in config.instruction_lists.items():
        allocations = {i.exec_uuid: i for i in config.executable_configs[worker]}
        inputs = config.input_config
        batches = config.schedule.num_batch
        sizes = []
        for arg, split in zip(inputs.mesh_arg_indices[worker], inputs.batch_invars[worker]):
            size = int(arguments[arg].nbytes)
            sizes.extend([size // batches] * batches if split else [size])
        assert len(sizes) == len(inputs.input_local_uuid_lists[worker])
        sizes = dict(zip(inputs.input_local_uuid_lists[worker], sizes))
        events = [Event(0, str(worker), "allocate", str(key), size=size, category="input")
                  for key, size in sizes.items()]
        boundaries = [len(events) - 1]
        boundary_buffers = [dict(sizes)] if owners is not None else None
        for tick, inst in enumerate(stream, 1):
            if inst.opcode == op.RUN:
                if inst.task_uuid in stage_execs:
                    stage = stage_execs[inst.task_uuid]
                    out_sizes = [prod(v.aval.shape) * np.dtype(v.aval.dtype).itemsize
                                 for v in stage.outvars]
                    aliases = {i: inst.input_uuids[i] for i, donated in
                               enumerate(stage.donated_invars) if donated}
                    category = "stage"
                else:
                    spec = allocations[inst.task_uuid]
                    assert isinstance(spec, runtime_emitter.AllocateZeroWorkerExecutableConfig)
                    out_sizes = [prod(shape) * np.dtype(dtype).itemsize for shape, dtype in
                                 zip(spec.grad_shard_shapes, spec.grad_shard_dtypes)]
                    aliases = {}
                    category = inst.info
                assert len(inst.output_uuids) == len(out_sizes)
                for i, (key, size) in enumerate(zip(inst.output_uuids, out_sizes)):
                    assert key not in sizes
                    sizes[key] = size
                    if i in aliases:
                        source = aliases[i]
                        assert sizes.pop(source) == size
                        events.append(Event(tick, str(worker), "retain", str(key), source=str(source)))
                        events.append(Event(tick, str(worker), "release", str(source)))
                    else:
                        events.append(Event(tick, str(worker), "allocate", str(key),
                                            size=size, category=category))
            elif inst.opcode == op.FREE:
                for key in inst.input_uuids:
                    sizes.pop(key)
                    events.append(Event(tick, str(worker), "release", str(key)))
            elif inst.opcode == op.SEND:
                assert inst.input_uuids[0] in sizes
            elif inst.opcode == op.RECV:
                assert inst.output_uuids[0] in sizes
            else:
                raise AssertionError(f"Unhandled instruction {inst.opcode}")
            boundaries.append(len(events) - 1)
            if boundary_buffers is not None:
                boundary_buffers.append(dict(sizes))

        checked = replay(events, capture=True)
        snapshots = checked["snapshots"]
        steps[worker] = [snapshots[i] if i >= 0 else 0 for i in boundaries]
        peaks[worker] = checked["devices"][str(worker)]["peak_bytes"]
        assert peaks[worker] == max(steps[worker])
        if boundary_buffers is not None:
            first = steps[worker].index(peaks[worker])
            owners[worker] = dict(checkpoint=first,
                                  buffers={int(k): int(v) for k, v in boundary_buffers[first].items()})
    return steps, peaks


class JointCpuLiveBytesTest(unittest.TestCase):
    def test_emitted_live_bytes(self):
        sizes = ((3, 4), (4, 5), (5, 2)) * 2
        donated = (True,) * 6 + (False,)
        is_batch = (False,) * 6 + (True,)
        placement = ManualStageOption([[0], [1, 2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        candidate = JointZeroBubbleCandidate("A", placement, ((10, 0, 1), (1, 1, 6)),
                                            (1, 0), update_seconds=(1, 1))
        for length in (12, 96):
            with self.subTest(length=length):
                shapes = sizes + ((length, 3),)
                avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
                with GradFuncTransformContext(ManualLayerOption().transform):
                    micro, size = trace_jaxpr_with_micro_batch(
                        lu.wrap_init(momentum_step), is_batch, 4, avals)
                    full, _ = trace_jaxpr_with_micro_batch(
                        lu.wrap_init(momentum_step), is_batch, 1, avals)
                arguments = tuple(jnp.ones(s, jnp.float32) for s in shapes)
                seen_peaks = {}
                calls = {}
                ticks = {}

                def compile_for(option):
                    return compile_case(micro, full, size, donated, is_batch, option, 4)

                for label, option in (("greedy", placement),
                                      ("joint", JointZeroBubbleStageOption((candidate,)))):
                    config, stages = compile_for(option)
                    steps, peaks = logical_bytes(config, arguments)
                    actual = defaultdict(list)

                    def observe(worker, values):
                        actual[worker].append(sum(int(v.nbytes) for v in values.values()))

                    interpret(config, stages, arguments, observe=observe)
                    self.assertEqual(steps, actual)
                    seen_peaks[label] = peaks
                    calls[label] = len(steps[0]) + len(steps[1])
                    ticks[label] = config.schedule.schedules
                self.assertNotEqual(ticks["greedy"], ticks["joint"])
                print(f"batch={length} peaks={seen_peaks} checkpoints={calls}")

                if seen_peaks["greedy"] == seen_peaks["joint"]:
                    print(f"batch={length} no_cap_separates_the_orders")
