"""Materialize actual Alpa worker instructions without GPU devices."""
from collections import Counter
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jax import core, linear_util as lu
from jax.interpreters import pxla
import jax.numpy as jnp

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.global_env import global_config
from alpa.pipeline_parallel import compile_executable as compiler, runtime_emitter
from alpa.pipeline_parallel.computation import XlaShardedPipelineComputation
from alpa.pipeline_parallel.schedules import create_pipeline_schedule
from alpa.pipeline_parallel.zb_joint import build_problem, select_compiler_pair
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from test_joint_cpu_cuts import train


class LocalMeshGroup(list):
    """Supply worker identities with no actors or device calls."""

    def __init__(self, count_):
        super().__init__(SimpleNamespace(mesh_id=i, workers=(i,)) for i in range(count_))
        self.collective_groups = [[None] * count_ for _ in range(count_)]

    def establish_nccl_group(self, src, dst, instantiate):
        if instantiate:
            raise AssertionError("CPU emitter fixture cannot start a collective")


def sharding(var):
    return pxla.ShardingSpec(tuple(pxla.NoSharding() for _ in var.aval.shape),
                             (pxla.Replicated(1),))


def fake_sharded_stages(pipeline):
    stages = []
    for stage, donation in zip(pipeline.stages, pipeline.donate_invars):
        hlo = SimpleNamespace(is_spmd_partitioned=lambda: True,
                              is_sharding_annotated=lambda: True,
                              to_string=lambda: "CPU instruction fixture")
        stages.append(XlaShardedPipelineComputation(
            stage.name, stage.invars, stage.outvars, hlo=hlo, donated_invars=donation,
            input_sharding_specs=[sharding(var) for var in stage.invars],
            output_sharding_specs=[sharding(var) for var in stage.outvars]))
    return stages


class JointCpuEmitterTest(unittest.TestCase):
    def test_real_emission_preserves_order_and_activation_lifetime(self):
        avals = tuple(core.ShapedArray(shape, jnp.float32)
                      for shape in ((3, 4), (4, 5), (5, 2), (8, 3)))
        batch = (False, False, False, True)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(train), batch, 2, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(train), batch, 1, avals)
        options = AutoShardingOption()
        for label, groups, costs in (
                ("A", [[0], [1, 2]], ((10, 0, 1), (1, 1, 6))),
                ("B", [[0, 1], [2]], ((1, 0, 1), (1, 1, 1)))):
            with self.subTest(cut=label):
                mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
                placement = ManualStageOption(groups, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
                pipeline = compiler._prepare_pipeline(
                    micro, full, size, (True, True, True, False), mesh, 2,
                    "zero_bubble", options, placement, joint_graph=True)
                updates = tuple((stage_id, m, 1)
                                for stage_id, m in pipeline.apply_grad_placement.items())
                graph = build_problem(label, costs, 2, ((0, 0),), schedule_tasks,
                                      dependency=pipeline.dependency, updates=updates)
                winner = select_compiler_pair({label: graph}, 64)
                schedule = create_pipeline_schedule(
                    "zero_bubble", pipeline.dependency, pipeline.meshes,
                    pipeline.apply_grad_placement, 2, joint_order=winner.order)
                emitter = runtime_emitter.PipelineInstEmitter(
                    stages=fake_sharded_stages(pipeline), global_invars=pipeline.global_invars,
                    grad_dummy_invars=pipeline.accumulator_mapping,
                    global_outvars=pipeline.global_outvars,
                    concat_vars_mapping=pipeline.concat_vars_mapping, mesh_group=LocalMeshGroup(2),
                    schedule=schedule, is_batch=batch, num_batch=2,
                    default_auto_sharding_option=options, manual_stage_option=placement,
                    flop_count=0, allreduce_groups=pipeline.allreduce_groups)
                transfer_ids = count()

                def register_transfer(spec, group, source, destination):
                    channel = next(transfer_ids)
                    return SimpleNamespace(is_local_allgather_task=False,
                                           send_worker_task_ids={source.mesh_id: channel},
                                           recv_worker_task_ids={destination.mesh_id: channel})

                with patch.object(global_config, "resharding_mode", "send_recv"), \
                     patch.object(runtime_emitter, "SymbolicReshardingTask",
                                  side_effect=register_transfer):
                    config = emitter.compile()
                self.assert_worker_buffers(config)
                weight_id = graph.stage_ids.index((1, "W"))
                shared = set(pipeline.stages[0].outvars) & set(pipeline.stages[weight_id].invars)
                if label == "A":
                    self.assertTrue(pipeline.dependency[weight_id, 0])
                    self.assertEqual(len(shared), 1)
                    self.assert_activation_lifetime(config, emitter, next(iter(shared)), weight_id)
                else:
                    # A local forward can re-emit a variable with the same
                    # identity. Its downstream producer is then local.
                    self.assertFalse(pipeline.dependency[weight_id, 0])
                print(f"cut={label} opcodes={dict(Counter(i.opcode.name for stream in config.instruction_lists.values() for i in stream))}")

    def assert_worker_buffers(self, config):
        op = runtime_emitter.PipelineInstType
        stage_ids = set(config.executable_uuids)
        for worker, stream in config.instruction_lists.items():
            expected = [config.executable_uuids[task[1]] for row in config.schedule.schedules
                        if (task := row[worker]) is not None]
            actual = [i.task_uuid for i in stream if i.opcode == op.RUN and i.task_uuid in stage_ids]
            self.assertEqual(actual, expected)
            live = set(config.input_config.input_local_uuid_lists[worker])
            for inst in stream:
                inputs = set(inst.input_uuids) if inst.input_uuids is not None else set()
                outputs = set(inst.output_uuids) if inst.output_uuids is not None else set()
                self.assertLessEqual(inputs, live, str(inst))
                if inst.opcode == op.FREE:
                    live.difference_update(inputs)
                live.update(outputs)
            self.assertLessEqual(set(config.output_local_uuid_list[worker]), live)

    def assert_activation_lifetime(self, config, emitter, var, weight_id):
        op = runtime_emitter.PipelineInstType
        for batch in range(2):
            source = emitter.env.get_var_mesh_uuid(var, batch, 0)
            target = emitter.env.get_var_mesh_uuid(var, batch, 1)
            sends = [i.task_uuid for i in config.instruction_lists[0]
                     if i.opcode == op.SEND and source in i.input_uuids]
            stream = config.instruction_lists[1]
            receives = [(j, i.task_uuid) for j, i in enumerate(stream)
                        if i.opcode == op.RECV and target in i.output_uuids]
            weight = [j for j, i in enumerate(stream)
                      if i.opcode == op.RUN and i.task_uuid == config.executable_uuids[weight_id]
                      and target in i.input_uuids]
            frees = [j for j, i in enumerate(stream) if i.opcode == op.FREE and target in i.input_uuids]
            self.assertEqual((len(sends), len(receives), len(weight), len(frees)), (1, 1, 1, 1))
            self.assertEqual(sends[0], receives[0][1])
            self.assertLess(receives[0][0], weight[0])
            self.assertLess(weight[0], frees[0])
