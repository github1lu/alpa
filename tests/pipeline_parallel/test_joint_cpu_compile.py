"""Trace real Alpa compiler graphs on CPU with the device boundary stubbed."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from jax import core, linear_util as lu
import jax.numpy as jnp

from alpa import (AutoShardingOption, JointZeroBubbleCandidate,
                  JointZeroBubbleStageOption, ManualLayerOption,
                  ManualStageOption, mark_pipeline_boundary,
                  plan_to_method, value_and_grad)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.parallel_plan import ClusterInfo, ParallelPlan, PipelinePlan
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zero_bubble import UnsplittableStage, schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch


def training_step(left, right, data):
    def loss(w0, w1):
        hidden = jnp.tanh(data @ w0)
        mark_pipeline_boundary()
        return jnp.mean((hidden @ w1) ** 2)

    _, (g0, g1) = value_and_grad(loss, argnums=(0, 1))(left, right)
    return left - .1 * g0, right - .1 * g1


class JointCpuCompileTest(unittest.TestCase):
    def test_candidates_are_isolated_and_winner_reaches_emitter(self):
        layer = ManualLayerOption()
        avals = (core.ShapedArray((3, 4), jnp.float32),
                 core.ShapedArray((4, 2), jnp.float32),
                 core.ShapedArray((8, 3), jnp.float32))
        batch = (False, False, True)
        donate = (True, True, False)
        with GradFuncTransformContext(layer.transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(training_step),
                                                       batch, 2, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(training_step),
                                                    batch, 1, avals)

        options = AutoShardingOption()
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        basic = ManualStageOption([[0], [1]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        alternate = replace(basic, submesh_autosharding_option_dicts=[
            {"force_batch_dim_to_mesh_dim": 0}, {}])
        a = JointZeroBubbleCandidate("A", basic, ((10, 0, 1), (1, 1, 6)), (1, 0),
                                     update_seconds=(1, 1))
        b = JointZeroBubbleCandidate("B", alternate, ((5, 0, 1), (2, 2, 8)), (1, 0),
                                     update_seconds=(1, 1))

        def prepare(placement, *, joint_graph=False):
            return compiler._prepare_pipeline(micro, full, size, donate, mesh, 2,
                                              "zero_bubble", options, placement,
                                              joint_graph=joint_graph)

        def signature(pipeline):
            def metadata(vars_):
                return [(v.aval.shape, str(v.aval.dtype)) for v in vars_]

            return (pipeline.dependency.tolist(), metadata(pipeline.global_outvars),
                    [metadata(stage.invars) for stage in pipeline.stages],
                    [metadata(stage.outvars) for stage in pipeline.stages],
                    pipeline.donate_invars, pipeline.apply_grad_placement)

        before_a, before_b = prepare(basic, joint_graph=True), prepare(alternate, joint_graph=True)
        after_b, after_a = prepare(alternate, joint_graph=True), prepare(basic, joint_graph=True)
        for first, second in ((before_a, after_a), (before_b, after_b)):
            self.assertEqual(signature(first), signature(second))
            self.assertIsNot(first.global_outvars, second.global_outvars)
            self.assertIsNot(first.accumulator_mapping, second.accumulator_mapping)
            self.assertIsNot(first.stages[0], second.stages[0])

        def fail_after_a(placement, *, joint_graph):
            prepared = prepare(placement, joint_graph=joint_graph)
            if placement is basic:
                prepared.global_outvars.clear()
                raise UnsplittableStage("fixture candidate failure")
            return prepared

        survivor = compiler._select_joint_pipeline(JointZeroBubbleStageOption((a, b)),
                                                   fail_after_a, 2)
        self.assertEqual(signature(survivor), signature(before_b))

        def compile_with_emitter(stage_option):
            isolated_mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)

            def virtual_launch(sliced):
                isolated_mesh.launched_physical_mesh_group = tuple(sliced)

            with patch.object(compiler, "shard_each_stage",
                              side_effect=lambda stages, *_: (stages, 0)) as shard, \
                 patch.object(isolated_mesh, "get_physical_mesh_group",
                              side_effect=virtual_launch), \
                 patch.object(compiler, "PipelineInstEmitter") as emitter:
                compiler.compile_pipeshard_executable_internal(
                    micro, full, size, donate, batch, isolated_mesh, 2, "zero_bubble", options,
                    stage_option, "joint_cpu", None, None, None, None)
            shard.assert_called_once()
            emitter.return_value.compile.assert_called_once()
            return emitter.call_args.kwargs

        emitted = compile_with_emitter(JointZeroBubbleStageOption((b, a)))
        schedule = emitted["schedule"]
        placement = emitted["manual_stage_option"]
        parallel_plan = ParallelPlan(ClusterInfo(1, 2), 2, options,
                                     PipelinePlan("zero_bubble", layer, placement), [])
        self.assertEqual(plan_to_method(parallel_plan).stage_option.zero_bubble_order,
                         schedule.joint_order)
        self.assertEqual(placement.submesh_autosharding_option_dicts, [{}, {}])
        self.assertEqual([task[1] for row in schedule.schedules
                          if (task := row[1]) is not None][:3], [1, 2, 3])
        greedy = compile_with_emitter(basic)["schedule"]
        self.assertIsNone(greedy.joint_order)
        self.assertEqual(greedy.schedules, schedule_tasks(
            greedy.num_mesh, greedy.num_batch, greedy.dependency, greedy.apply_grad_placement))


if __name__ == "__main__":
    unittest.main()
