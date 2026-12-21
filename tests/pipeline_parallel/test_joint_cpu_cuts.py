"""Exercise real compiler preparation for two different layer partitions."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from jax import core, linear_util as lu
import jax.numpy as jnp

from alpa import (AutoShardingOption, JointZeroBubbleCandidate,
                  JointZeroBubbleStageOption, ManualLayerOption,
                  ManualStageOption, mark_pipeline_boundary, value_and_grad)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import build_problem, evaluate, stage_labels
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch


def train(left, middle, right, data):
    def loss(w0, w1, w2):
        hidden = jnp.tanh(data @ w0)
        mark_pipeline_boundary()
        hidden = jnp.tanh(hidden @ w1)
        mark_pipeline_boundary()
        return jnp.mean((hidden @ w2) ** 2)

    weights = left, middle, right
    _, gradients = value_and_grad(loss, argnums=(0, 1, 2))(*weights)
    return tuple(weight - .1 * grad for weight, grad in zip(weights, gradients))


class JointCpuCutsTest(unittest.TestCase):
    def test_each_cut_reaches_emitter_with_its_own_graph(self):
        avals = tuple(core.ShapedArray(shape, jnp.float32)
                      for shape in ((3, 4), (4, 5), (5, 2), (8, 3)))
        batch = (False, False, False, True)
        donate = (True, True, True, False)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(train), batch, 2, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(train), batch, 1, avals)
        options = AutoShardingOption()
        first = ManualStageOption([[0], [1, 2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        second = replace(first, forward_stage_layer_ids=[[0, 1], [2]])
        placements = dict(A=first, B=second)
        cheap = {"A": ((10, 0, 1), (1, 1, 6)), "B": ((1, 0, 1), (1, 1, 1))}
        expensive = ((20, 0, 5), (10, 10, 10))

        def mesh():
            return VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)

        prepared = {name: compiler._prepare_pipeline(
            micro, full, size, donate, mesh(), 2, "zero_bubble", options, placement,
            joint_graph=True) for name, placement in placements.items()}

        local_by_cut = {}
        cases = ((winner, ids, owner) for winner, owner in (("A", 1), ("B", 0))
                 for ids in (("A", "B"), ("B", "A")))
        for winner, ids, owner in cases:
            with self.subTest(winner=winner, enumeration=ids):
                active_mesh = mesh()

                def virtual_launch(slices):
                    active_mesh.launched_physical_mesh_group = tuple(slices)

                candidates = tuple(JointZeroBubbleCandidate(
                    name, placements[name], cheap[name] if name == winner else expensive,
                    (1, 0), update_seconds=(1, 1)) for name in ids)
                with patch.object(compiler, "shard_each_stage",
                                  side_effect=lambda stages, *_: (stages, 0)) as shard, \
                     patch.object(active_mesh, "get_physical_mesh_group",
                                  side_effect=virtual_launch), \
                     patch.object(compiler, "PipelineInstEmitter") as emitter:
                    compiler.compile_pipeshard_executable_internal(
                        micro, full, size, donate, batch, active_mesh, 2, "zero_bubble",
                        options, JointZeroBubbleStageOption(candidates), "joint_cuts",
                        None, None, None, None)
                shard.assert_called_once()
                emitter.return_value.compile.assert_called_once()
                emitted = emitter.call_args.kwargs
                actual = emitted["schedule"]
                self.assertEqual(emitted["manual_stage_option"].forward_stage_layer_ids,
                                 placements[winner].forward_stage_layer_ids)
                self.assertEqual(actual.dependency.tolist(), prepared[winner].dependency.tolist())
                self.assertEqual(actual.apply_grad_placement, prepared[winner].apply_grad_placement)
                middle = micro.jaxpr.invars[1]
                actual_owners = [mesh_id for mesh_id, stage in enumerate(emitted["stages"][:2])
                                 if middle in stage.invars]
                self.assertEqual(actual_owners, [owner])
                graph = build_problem(
                    winner, cheap[winner], 2, ((0, 0),), schedule_tasks,
                    dependency=prepared[winner].dependency,
                    updates=tuple((i, m, 1)
                                  for i, m in prepared[winner].apply_grad_placement.items()))
                expected_ticks = evaluate(graph, actual.joint_order, materialize_ticks=True).ticks
                self.assertEqual(actual.schedules, expected_ticks)
                labels = stage_labels(2)
                local_orders = tuple(tuple((*labels[stage], batch_id)
                                           for row in actual.schedules
                                           if row[mesh_id] is not None
                                           for batch_id, stage in (row[mesh_id],)
                                           if stage < len(labels)) for mesh_id in range(2))
                self.assertEqual(local_orders, actual.joint_order)
                if winner == "A":
                    self.assertNotEqual(local_orders, graph.existing_order)
                else:
                    self.assertEqual(local_orders, graph.existing_order)
                self.assertEqual(local_orders, local_by_cut.setdefault(winner, local_orders))
                ticks = {task: i for i, row in enumerate(actual.schedules)
                         for task in row if task is not None}
                for batch_id, consumer in ticks:
                    for producer, depends in enumerate(actual.dependency[consumer]):
                        if depends:
                            self.assertLess(ticks[batch_id, producer], ticks[batch_id, consumer])
                print(f"cut={winner} middle_parameter_mesh={owner} order={actual.joint_order}")
        self.assertNotEqual(local_by_cut["A"], local_by_cut["B"])
