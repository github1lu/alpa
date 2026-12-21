"""Inspect logical live bytes across bounded compiler order neighborhoods."""
from collections import defaultdict
from dataclasses import replace
import json
import unittest

from jax import core, linear_util as lu
import jax.numpy as jnp

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import build_problem, search
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret
from test_joint_cpu_optimizer_state import momentum_step


class JointCpuOrderMemoryTest(unittest.TestCase):
    def test_order_space_logical_peaks(self):
        shapes = ((3, 4), (4, 5), (5, 2)) * 2 + ((96, 3),)
        avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        batch = (False,) * 6 + (True,)
        donated = (True,) * 6 + (False,)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 4, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 1, avals)
        arguments = tuple(jnp.ones(s, jnp.float32) for s in shapes)
        for name, cuts in (("A", [[0], [1, 2]]), ("B", [[0, 1], [2]])):
            with self.subTest(cut=name):
                option = ManualStageOption(cuts, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
                mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
                prepared = compiler._prepare_pipeline(micro, full, size, donated, mesh, 4,
                                                      "zero_bubble", AutoShardingOption(), option,
                                                      joint_graph=True)
                cache = {}
                caps = None

                def admission(execution):
                    order = tuple(tuple(t for t in execution.trace if t[0] == mesh_idx and t[1] != "U")
                                  for mesh_idx in range(2))
                    if order not in cache:
                        config, stages = compile_case(
                            micro, full, size, donated, batch,
                            replace(option, zero_bubble_order=order), 4)
                        owners = {}
                        steps, peaks = logical_bytes(config, arguments, owners=owners)
                        cache[order] = (config, stages, steps, peaks, owners)
                    peaks = cache[order][3]
                    fits = caps is None or all(peaks[m] <= caps[m] for m in caps)
                    return ("modeled_fit" if fits else "over_cap"), peaks

                phases = ((10, 0, 1), (1, 1, 6))
                graph = build_problem(name, phases, 4, ((0, 0),), schedule_tasks,
                                      dependency=prepared.dependency, updates=tuple(
                                          (i, m, 1) for i, m in prepared.apply_grad_placement.items()),
                                      memory=admission)
                scores = search({name: graph}, {name: ()}, (name,), budget=64)
                self.assertLessEqual(len(scores.scores), 64)
                self.assertEqual(len(scores.scores), len(cache))
                fastest = scores.winner

                def verify(order):
                    config, stages, expected, _, _ = cache[order]
                    actual = defaultdict(list)

                    def observe(worker, local):
                        actual[worker].append(sum(int(v.nbytes) for v in local.values()))

                    interpret(config, stages, arguments, observe=observe)
                    self.assertEqual(expected, actual)

                verify(graph.existing_order)
                verify(fastest.order)
                for score in scores.scores:
                    peak_map = cache[score.order][4]
                    self.assertEqual(score.peaks, {m: sum(info["buffers"].values())
                                                  for m, info in peak_map.items()})
                    print(json.dumps(dict(cut=name, order=score.order,
                                          time=score.execution.time,
                                          peaks=score.peaks, owners=peak_map)))
                minima = {m: min(s.peaks[m] for s in scores.scores) for m in fastest.peaks}
                separable = [m for m in minima if minima[m] < fastest.peaks[m]]
                capped = None
                if separable:
                    limiting = separable[0]
                    caps = {m: max(s.peaks[m] for s in scores.scores) for m in minima}
                    caps[limiting] = (fastest.peaks[limiting] + minima[limiting]) // 2
                    admitted = search({name: graph}, {name: ()}, (name,), budget=64)
                    self.assertLessEqual(len(admitted.scores), 64)
                    self.assertTrue(any(s.order == fastest.order and s.memory_status == "over_cap"
                                        for s in admitted.scores)
                                    or admission(fastest.execution)[0] == "over_cap")
                    if admitted.winner:
                        self.assertTrue(all(admitted.winner.peaks[m] <= caps[m] for m in caps))
                        verify(admitted.winner.order)
                        capped = dict(time=admitted.winner.execution.time,
                                      peaks=admitted.winner.peaks)
                print(json.dumps(dict(cut=name, count=len(scores.scores), fastest_time=fastest.execution.time,
                                      fastest_peaks=fastest.peaks, minimum_by_mesh=minima,
                                      distinct_peak_vectors=len({tuple(s.peaks.values())
                                                                 for s in scores.scores}),
                                      caps=caps, capped=capped)))
