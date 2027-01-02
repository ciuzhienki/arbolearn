"""Check the diagnostic schedule against one uninterrupted CPU scan."""

import importlib.util
import unittest

if importlib.util.find_spec("jax") is not None:
    import numpy as np
    import schedule
    from schedule import jax, peer
    from test_continuation import sample


@unittest.skipUnless(importlib.util.find_spec("jax"), "optional JAX comparison")
class Schedule(unittest.TestCase):
    def test_repeated_inputs_have_continuous_adam_time(self):
        if jax.default_backend() != "cpu":
            self.skipTest("run with JAX_PLATFORMS=cpu")
        data = sample("mse") | {"backend": "cpu"}
        report = schedule.run(data)
        self.assertEqual(
            [(s["step"], s["clock"]) for s in report["checks"]],
            [(33, 33), (129, 129), (1089, 1089), (1090, None)],
        )

        # This fixture has one row per batch. Repeat the same 32 rows, but
        # give every update a distinct position on a single Adam schedule.
        _, arrays = schedule.fixture(data)
        program = peer.prepare(data["spec"], arrays, True, jax.devices()[0])
        corrections = peer.control.adam_schedule(1090)
        rows = np.tile(np.arange(1, 33) % 16, 34)
        x, y = (a[rows, None, :] for a in arrays[1:3])
        prefix = program.sequence[0][0]
        state, first = program.advance(program.initial(), (prefix, corrections[0]))
        state, losses = peer.advance_group(
            program.scan, state, (x, y, corrections[1:-1])
        )
        state, last = program.advance(state, (prefix, corrections[-1]))
        np.testing.assert_array_equal(report["losses"], np.r_[first, losses, last])
        expected = schedule.snapshot(
            state, data["spec"], arrays[3:], 1090, ordinary=True
        )
        self.assertEqual(report["checks"][-1], expected)


if __name__ == "__main__":
    unittest.main()
