"""Exercise the production graph rewrite and schedule without a JAX install."""
from collections import namedtuple
import operator
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluate import load_scheduler, simulate

zb = load_scheduler()


class ScheduleTest(unittest.TestCase):

    def test_replay(self):
        result, trace = simulate(4, 16, (1, 1, 1), 0, True, integrated=True)
        self.assertEqual(len(trace), 11 * 16)
        self.assertEqual(result["peak_live_batches"], 4)
        self.assertEqual(sum(op == "BW" for _, _, op, _, _ in trace), 16)
        self.assertAlmostEqual(result["utilization"], 48 / result["time"])

    def test_schedule(self):
        for n in (2, 3, 4, 8, 16):
            for m in (1, 2, 5, 16, 64):
                count = 3 * n - 1
                apply = {count + i: i for i in range(n)}
                deps = [[0] * (count + n) for _ in range(count + n)]
                for i in range(1, 2 * n - 1):
                    deps[i][i - 1] = 1
                for i in range(n):
                    deps[count - 1 - i][2 * n - 1 - max(i, 1)] = 1
                ticks = zb.schedule_tasks(n, m, deps, apply)
                self.assertEqual(ticks[-1], [(m-1, count+i) for i in range(n)])
                owners = list(range(n)) + list(range(n-1, 0, -1)) + list(range(n-1, -1, -1))
                done = [0] * count
                for tick in ticks[:-1]:
                    for mesh, task in enumerate(tick):
                        if task:
                            b, stage = task
                            self.assertEqual(mesh, owners[stage])
                            self.assertEqual(b, done[stage])
                            for p, edge in enumerate(deps[stage]):
                                if edge:
                                    self.assertGreater(done[p], b)
                    for task in tick:
                        if task:
                            done[task[1]] += 1
                    for i in range(n):
                        self.assertLessEqual(done[i] - done[count-1-i], n)
                self.assertEqual(done, [m] * count)

    def test_cycle(self):
        deps = [[0] * 5 for _ in range(5)]
        deps[1][2] = deps[2][1] = 1
        with self.assertRaisesRegex(ValueError, "Deadlock"):
            zb.schedule_tasks(2, 4, deps, {})


# Stand-ins for JAX's SSA records. The scalar interpreter below runs the
# emitted equations, including marker renaming and cross-stage values.
class Var:
    aval = None


Stage = namedtuple("Stage", "name invars outvars eqns consts_dir")
Eqn = namedtuple("Eqn", "invars outvars primitive params effects", defaults=[None, ()])


def marker(inputs, outputs, name, kind):
    return Eqn(inputs, outputs, "identity", dict(name=name, mark_type=kind))


def clone(e, inputs, outputs=None):
    return e._replace(invars=inputs, outvars=outputs or e.outvars)


def execute(stage, env):
    local = {v: env[v] for v in stage.invars}
    local.update(stage.consts_dir)
    for e in stage.eqns:
        args = [local[v] if isinstance(v, Var) else v for v in e.invars]
        values = args if e.primitive == "identity" else [e.primitive(*args)]
        local.update(zip(e.outvars, values))
    env.update((v, local[v]) for v in stage.outvars)


class SplitTest(unittest.TestCase):

    def test_scalar_backprop(self):
        # y = x*a*b; loss = y**2/2. Shared y feeds both dx and db.
        x, a, b, h, y, dh, da, db, acc_a, acc_b = [Var() for _ in range(10)]
        f0 = Stage("f0", [x, a], [h], [Eqn([x, a], [h], operator.mul)], {})
        f1 = Stage("f1", [h, b], [y], [Eqn([h, b], [y], operator.mul)], {})
        u, v, w, acc, grad, tmp, weight, total = [Var() for _ in range(8)]
        body = [Eqn([u, 1], [grad], operator.mul),
                Eqn([grad, w], [tmp], operator.mul),
                Eqn([grad, v], [weight], operator.mul),
                Eqn([weight, acc], [total], operator.add)]
        call = SimpleNamespace(invars=[u, v, w, acc], outvars=[tmp, total],
                               constvars=[], eqns=body)
        args = [Var() for _ in range(4)]
        results = [Var(), Var()]
        inputs = [y, h, b, acc_b]
        bw1 = Stage("bw1", inputs, [dh, db], [
            marker(inputs, args, "bw1", "start"),
            Eqn(args, results, "call", dict(call_jaxpr=call)),
            marker(results, [dh, db], "bw1", "end")], {})
        bw0 = Stage("bw0", [dh, x, acc_a], [da], [
            Eqn([dh, x], [tmp], operator.mul),
            Eqn([tmp, acc_a], [da], operator.add)], {})
        modules = {
            "jax.core": SimpleNamespace(Var=Var, DropVar=type(None), named_call_p="call"),
            "alpa.pipeline_parallel.computation": SimpleNamespace(JaxPipelineComputation=Stage),
            "alpa.pipeline_parallel.primitive_def": SimpleNamespace(mark_pipeline_jaxpreqn=marker),
            "alpa.util": SimpleNamespace(clone_jaxpr_eqn=clone),
        }
        with patch.dict(sys.modules, modules):
            stages, placement = zb.split_backward_stages(
                [f0, f1, bw1, bw0], 2, lambda aval: Var())
        self.assertEqual(placement, [0, 1, 1, 1, 0])
        self.assertEqual(len(stages[2].outvars), 2)
        self.assertNotIn(acc_b, stages[2].invars)
        self.assertIn(acc_b, stages[3].invars)
        deps = [[bool(set(s.invars) & set(p.outvars)) for p in stages]
                for s in stages]
        xs = [2, -1, 4, 3, -2]
        envs = [{x: value, a: 3, b: -2} for value in xs]
        for tick in zb.schedule_tasks(2, len(xs), deps, {}):
            for task in tick:
                if task:
                    mb, index = task
                    env = envs[mb]
                    for buf, result in [(acc_a, da), (acc_b, db)]:
                        if buf in stages[index].invars:
                            env[buf] = envs[mb-1][result] if mb else 0
                    execute(stages[index], env)
        self.assertEqual(envs[-1][da], sum(t*t*3*4 for t in xs))
        self.assertEqual(envs[-1][db], sum(t*t*9*(-2) for t in xs))
