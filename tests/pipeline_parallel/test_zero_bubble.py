"""End-to-end numerical check on a Ray cluster with two or more GPUs."""
import unittest

from alpa import PipeshardParallel, parallelize
from alpa.testing import PipelineBasicTest, assert_allclose, get_mlp_train_state_and_step


class ZeroBubbleTest(PipelineBasicTest):

    def test_training(self):
        state, batch, step = get_mlp_train_state_and_step(
            batch_size=64, hidden_size=16, add_manual_pipeline_marker=True)
        expected = []
        for _ in range(3):
            state, loss = step(state, batch)
            expected.append((state, loss))

        for name in ("1f1b", "zero_bubble"):
            with self.subTest(schedule=name):
                state, batch, _ = get_mlp_train_state_and_step(
                    batch_size=64, hidden_size=16, add_manual_pipeline_marker=True)
                method = PipeshardParallel(num_micro_batches=4,
                                           layer_option="manual",
                                           pipeline_schedule=name)
                train = parallelize(step, method=method)
                executable = train.get_executable(state, batch)
                self.assertEqual(executable.schedule.name, name)
                if name == "zero_bubble":
                    self.assertEqual(executable.stages[2].name, "zb_b_2")
                    self.assertEqual(executable.stages[3].name, "zb_w_2")
                for ref, ref_loss in expected:
                    state, loss = train(state, batch)
                    assert_allclose(ref.params, state.params, 1e-3, 1e-3)
                    assert_allclose(ref.opt_state, state.opt_state, 1e-3, 1e-3)
                    assert_allclose(ref_loss, loss, 1e-3, 1e-3)


if __name__ == "__main__":
    unittest.main()
