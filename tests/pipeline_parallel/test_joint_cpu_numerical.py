"""Run emitted instruction streams with eager Jaxpr and an independent FIFO."""
from collections import defaultdict, deque
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, JointZeroBubbleCandidate,
                  JointZeroBubbleStageOption, ManualLayerOption, ManualStageOption)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.global_env import global_config
from alpa.pipeline_parallel import compile_executable as compiler, runtime_emitter
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from test_joint_cpu_cuts import train
from test_joint_cpu_emitter import LocalMeshGroup, fake_sharded_stages


def interpret(config, stages, arguments, *, fault=None, observe=None, observe_stage=None):
    """One ready instruction per worker per pass, with ordered CPU mailboxes."""
    op = runtime_emitter.PipelineInstType
    stage_executables = dict(zip(config.executable_uuids, stages))
    inputs = config.input_config
    buffers = {}
    streams = {}
    for worker in config.instruction_lists:
        parts = []
        for i, split in zip(inputs.mesh_arg_indices[worker], inputs.batch_invars[worker]):
            parts.extend(jnp.split(arguments[i], config.schedule.num_batch)
                         if split else [arguments[i]])
        assert len(parts) == len(inputs.input_local_uuid_lists[worker])
        buffers[worker] = dict(zip(inputs.input_local_uuid_lists[worker], parts))
        streams[worker] = deque(config.instruction_lists[worker])
        if observe is not None:
            observe(worker, buffers[worker])

    channels = defaultdict(deque)
    sends = defaultdict(list)
    receives = defaultdict(list)
    first_channel = None
    first_value = None
    while any(streams.values()):
        progressed = False
        for worker, queue in streams.items():
            if not queue:
                continue
            instruction = queue[0]
            opcode = instruction.opcode
            task_id = instruction.task_uuid
            local = buffers[worker]
            if opcode == op.RECV and not channels[task_id]:
                continue
            queue.popleft()
            progressed = True
            if opcode == op.SEND:
                source = instruction.input_uuids[0]
                value = local[source]
                if first_channel is None:
                    first_channel, first_value = task_id, value
                drop = False
                if task_id == first_channel and len(sends[task_id]) == 1:
                    if fault == "stale":
                        value = first_value
                    elif fault == "drop":
                        drop = True
                if not drop:
                    channels[task_id].append((source, value))
                sends[task_id].append(source)
            elif opcode == op.RECV:
                source, value = channels[task_id].popleft()
                local[instruction.output_uuids[0]] = value
                receives[task_id].append(source)
            elif opcode == op.RUN:
                args = [local[key] for key in instruction.input_uuids]
                if task_id in stage_executables:
                    stage = stage_executables[task_id]
                    jaxpr = stage.closed_jaxpr()
                    if observe_stage is not None:
                        observe_stage(config.executable_uuids.index(task_id), jaxpr, args)
                    values = core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, *args)
                    donation = config.xla_stages[config.executable_uuids.index(task_id)].donated_invars
                    for key, donated in zip(instruction.input_uuids, donation):
                        if donated:
                            local.pop(key)
                else:
                    allocation = next(item for item in config.executable_configs[worker]
                                      if item.exec_uuid == task_id)
                    assert isinstance(allocation, runtime_emitter.AllocateZeroWorkerExecutableConfig)
                    values = [jnp.zeros(shape, dtype) for shape, dtype in
                              zip(allocation.grad_shard_shapes, allocation.grad_shard_dtypes)]
                assert len(values) == len(instruction.output_uuids)
                local.update(zip(instruction.output_uuids, values))
            elif opcode == op.FREE:
                for key in instruction.input_uuids:
                    local.pop(key)
            else:
                raise AssertionError(f"Unsupported CPU fixture instruction {opcode}")
            if observe is not None:
                observe(worker, local)
        assert progressed, "Deadlock in emitted instruction streams"
    assert not any(channels.values())
    assert sends == receives
    outputs = []
    for spec in config.output_placement_specs:
        worker, = spec.mesh_ids
        index = len([m for m in outputs if m[0] == worker])
        uuid = config.output_local_uuid_list[worker][index]
        outputs.append((worker, buffers[worker][uuid]))
    return tuple(value for _, value in outputs), dict(sends)


def compile_case(micro, full, size, donated, is_batch, option, batches, *, expect_rejection=False):
    mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
    recorded = []
    task_identity = defaultdict(list)
    original_tick = runtime_emitter.PipelineInstEmitter._compile_exec_one_mesh
    options = AutoShardingOption()

    def record_stage(self, mesh_idx, task, executable_uuids, donations, instructions):
        original_tick(self, mesh_idx, task, executable_uuids, donations, instructions)
        task_identity[mesh_idx].append(task)

    def shard_fake(stages, _meshes, _schedule, _count, _mapping, _inputs,
                   _grad_outputs, donations, *_):
        assert not expect_rejection, "Rejected candidate reached stage sharding"
        recorded.extend(stages)
        return fake_sharded_stages(stages, donations), 0

    def virtual_launch(_slices):
        assert not expect_rejection, "Rejected candidate reached mesh launch"
        mesh.launched_physical_mesh_group = LocalMeshGroup(2)

    channels = count()

    def register(_spec, _group, source, destination):
        channel = next(channels)
        return SimpleNamespace(is_local_allgather_task=False,
                               send_worker_task_ids={source.mesh_id: channel},
                               recv_worker_task_ids={destination.mesh_id: channel})

    with patch.object(compiler, "shard_each_stage", side_effect=shard_fake), \
         patch.object(mesh, "get_physical_mesh_group", side_effect=virtual_launch), \
         patch.object(global_config, "resharding_mode", "send_recv"), \
         patch.object(runtime_emitter.PipelineInstEmitter, "_compile_exec_one_mesh", record_stage), \
         patch.object(runtime_emitter, "SymbolicReshardingTask", side_effect=register):
        config = compiler.compile_pipeshard_executable_internal(
            micro, full, size, donated, is_batch, mesh, batches, "zero_bubble", options,
            option, "joint_cpu_numerical", None, None, None, None)
    for worker, emitted in task_identity.items():
        assert emitted == [row[worker] for row in config.schedule.schedules
                           if row[worker] is not None]
    return config, recorded



class JointCpuNumericalTest(unittest.TestCase):
    def test_selected_streams_equal_full_batch_updates(self):
        shapes = ((3, 4), (4, 5), (5, 2), (8, 3))
        avals = tuple(core.ShapedArray(shape, jnp.float32) for shape in shapes)
        is_batch = (False, False, False, True)
        donated = (True, True, True, False)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(train), is_batch, 2, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(train), is_batch, 1, avals)
        cut_options = {
            "A": ManualStageOption([[0], [1, 2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}]),
            "B": ManualStageOption([[0, 1], [2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}]),
        }
        easy = {"A": ((10, 0, 1), (1, 1, 6)), "B": ((1, 0, 1), (1, 1, 1))}
        expensive = ((20, 0, 5), (10, 10, 10))

        for winner in cut_options:
            with self.subTest(winner=winner):
                variants = {"greedy": compile_case(micro, full, size, donated, is_batch, cut_options[winner], 2)}
                candidates = tuple(JointZeroBubbleCandidate(
                    key, order, easy[key] if key == winner else expensive, (1, 0),
                    update_seconds=(1, 1)) for key, order in cut_options.items())
                variants["joint"] = compile_case(micro, full, size, donated, is_batch,
                                                 JointZeroBubbleStageOption(candidates), 2)
                self.assertEqual(variants["joint"][0].manual_stage_option.forward_stage_layer_ids,
                                 cut_options[winner].forward_stage_layer_ids)
                rng = np.random.default_rng(10621)
                original = tuple(jnp.asarray(rng.normal(0, .25, shape), dtype=jnp.float32)
                                 for shape in shapes[:-1])
                state = {arm: original for arm in variants}
                ref = original
                for step in range(3):
                    data = jnp.asarray(rng.normal(0, 1, shapes[-1]), dtype=jnp.float32)
                    ref = train(*ref, data)
                    for arm, (config, stages) in variants.items():
                        state[arm], transfers = interpret(config, stages, (*state[arm], data))
                        self.assertTrue(all(len(sources) == 2 for sources in transfers.values()))
                        errors = []
                        for actual, expected in zip(state[arm], ref):
                            np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)
                            errors.append(float(np.max(np.abs(actual - expected))))
                        print(f"cut={winner} arm={arm} step={step} "
                              f"max_abs={max(errors):.9g} channels={len(transfers)}")
