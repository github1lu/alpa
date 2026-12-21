"""Structural falsification of retained outputs in the singleton estimator."""
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jax import core
import jax.numpy as jnp

from alpa.global_env import global_config
from alpa.pipeline_parallel import runtime_emitter
from alpa.pipeline_parallel.schedules import create_pipeline_schedule
from alpa.pipeline_parallel.zb_joint import UnsupportedGraph
from alpa.pipeline_parallel.zb_logical_memory import singleton_logical_peaks
from study_joint_cpu_cap_timing import emitter_fixture
from test_joint_cpu_emitter import LocalMeshGroup, fake_sharded_stages
from test_joint_cpu_live_bytes import logical_bytes


def emit(pipeline, schedule, batch):
    counter = count()

    def register(_spec, _group, source, dest):
        channel = next(counter)
        return SimpleNamespace(is_local_allgather_task=False,
                               send_worker_task_ids={source.mesh_id: channel},
                               recv_worker_task_ids={dest.mesh_id: channel})

    emitter = runtime_emitter.PipelineInstEmitter(
        stages=fake_sharded_stages(pipeline.stages, pipeline.donate_invars),
        global_invars=pipeline.global_invars, grad_dummy_invars=pipeline.accumulator_mapping,
        global_outvars=pipeline.global_outvars, concat_vars_mapping=pipeline.concat_vars_mapping,
        mesh_group=LocalMeshGroup(2), schedule=schedule, is_batch=batch, num_batch=4,
        default_auto_sharding_option=SimpleNamespace(), manual_stage_option=pipeline.placement,
        flop_count=0, allreduce_groups=pipeline.allreduce_groups)
    with patch.object(global_config, "resharding_mode", "send_recv"), \
         patch.object(runtime_emitter, "SymbolicReshardingTask", side_effect=register):
        return emitter.compile()


class JointCpuPreshardOutputsTest(unittest.TestCase):
    def test_returned_activation_keeps_only_its_producer_storage(self):
        _, _, _, _, batch, shapes, _, prepared = emitter_fixture()
        pipeline = prepared["A"]
        activation, = set(pipeline.stages[0].outvars) & set(pipeline.stages[3].invars)
        downstream_update = next(i for i, mesh in pipeline.apply_grad_placement.items() if mesh == 1)
        padding = pipeline.gensym_func(core.ShapedArray((4096,), jnp.float32))
        stages = list(pipeline.stages)
        stage = stages[downstream_update]
        stages[downstream_update] = replace(stage, outvars=[*stage.outvars, padding])
        pipeline = replace(pipeline, stages=stages,
                           global_outvars=[*pipeline.global_outvars, activation, padding])
        schedule = create_pipeline_schedule("zero_bubble", pipeline.dependency, pipeline.meshes,
                                            pipeline.apply_grad_placement, 4)
        arguments = tuple(jnp.zeros(s, jnp.float32) for s in shapes)
        config = emit(pipeline, schedule, batch)
        self.assertEqual(tuple(config.output_placement_specs[-2].mesh_ids), (0,))
        self.assertEqual(tuple(config.output_placement_specs[-1].mesh_ids), (1,))
        _, observed = logical_bytes(config, arguments)
        predicted = singleton_logical_peaks(pipeline, schedule, batch)
        print(f"retained_activation_shape={activation.aval.shape} emitted={observed} "
              f"pre_sharding={predicted}")
        self.assertEqual(observed, predicted)

    def test_malformed_stage_metadata_is_unsupported(self):
        *_, batch, _shapes, _cuts, prepared = emitter_fixture()
        pipeline = prepared["A"]
        schedule = create_pipeline_schedule("zero_bubble", pipeline.dependency, pipeline.meshes,
                                            pipeline.apply_grad_placement, 4)
        donations = list(pipeline.donate_invars)
        donations[0] = tuple(donations[0]) + (True,) * 12
        with self.assertRaises(UnsupportedGraph):
            singleton_logical_peaks(replace(pipeline, donate_invars=donations), schedule, batch)
        stages = list(pipeline.stages)
        stage = stages[0]
        stages[0] = replace(stage, outvars=[*stage.outvars, stage.outvars[0]])
        with self.assertRaises(UnsupportedGraph):
            singleton_logical_peaks(replace(pipeline, stages=stages), schedule, batch)
