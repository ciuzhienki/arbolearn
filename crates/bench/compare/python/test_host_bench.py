"""Check player coordinates, state handles, and visit counts in the host driver."""

import io
import unittest
from contextlib import redirect_stderr

import host_bench as bench
import host_model as host
import jax
import jax.numpy as jnp
import neural_bench as neural
import numpy as np
import othello_net as net
from arbolearn_jax import Prediction


class HostTest(unittest.TestCase):
    def test_a_zero_prior_is_distinct_from_an_illegal_move(self):
        pred = Prediction(
            state=None,
            player=jnp.array([1, 0]),
            value=jnp.array([[-0.5, 0.5], [1, -1]]),
            legal=jnp.array([[True, False, True], [False, False, False]]),
            priors=jnp.array([[0, 42, 0.2], [0, 0, 0]]),
        )
        np.testing.assert_allclose(
            host.pack(pred), [[1, -0.5, 0, -1, 0.2], [0, 1, -1, -1, -1]]
        )

    def test_unequal_batches_write_contiguous_states_even_at_capacity(self):
        roots = jax.vmap(net.ENV.init)(jax.random.split(jax.random.key(1), 2))
        params = net.initialize(4, 1)
        model = host.Resident(params, roots, budget=2, rows=3)
        evaluate = jax.jit(neural.prediction)
        predictions = model.start(roots)
        self.assertEqual(predictions.shape, (2, 67))
        reference = [jax.tree.map(lambda x, i=i: x[i], roots) for i in range(2)]
        for handles in [[1], [2, 0], [3]]:
            moves = [int(reference[h].legal_action_mask.argmax()) for h in handles]
            requests = np.column_stack((handles, moves))
            actual = model.step(requests)
            children = [
                net.ENV.step(reference[handle], jnp.int32(move))
                for handle, move in zip(handles, moves, strict=True)
            ]
            reference.extend(children)
            # Match the network batch shape. A single row can use different GPU arithmetic.
            padded = children + [children[0]] * (3 - len(children))
            state = jax.tree.map(lambda *xs: jnp.stack(xs), *padded)
            expected = evaluate(params, state)
            count = len(children)
            np.testing.assert_array_equal(actual[:, 0], expected.player[:count])
            np.testing.assert_array_equal(actual[:, 2:] >= 0, expected.legal[:count])
            np.testing.assert_allclose(
                actual[:, 1], expected.value[:count, 0], atol=2e-5
            )
            weights = np.where(expected.legal, expected.priors, -1)
            np.testing.assert_allclose(actual[:, 2:], weights[:count], atol=2e-5)
            self.assertEqual(model.used, len(reference))
            for i, state in enumerate(reference):
                for stored, expected in zip(
                    jax.tree.leaves(model.pool), jax.tree.leaves(state), strict=True
                ):
                    np.testing.assert_array_equal(stored[i], expected)
        with self.assertRaisesRegex(ValueError, "state pool"):
            model.step(requests)
        model.start(roots)
        # Slot two still has bits in it but belongs to the previous group.
        self.assertTrue(np.all(model.step([[2, moves[0]]]) == -1))
        self.assertTrue(np.all(model.step([[0, 64]]) == -1))

    def test_visits_must_match_both_the_legal_set_and_budget(self):
        legal = np.array([[True, False, True]])
        bench.verify(np.array([2]), np.array([[1, 0, 2]]), legal, 3)
        for action, visits in [
            (0, [0, 1, 2]),
            (1, [2, 0, 1]),
            (3, [3, 0, 0]),
            (2, [0, 0, 1]),
            (0, [4, 0, -1]),
        ]:
            with self.assertRaises(RuntimeError):
                bench.verify(np.array([action]), np.array([visits]), legal, 3)

    def test_short_frames_and_invalid_workloads_fail_before_allocating(self):
        with self.assertRaisesRegex(EOFError, "expected 4"):
            host.read(io.BytesIO(b"hi"), 4)
        base = ["cpu", "directory", "--batches", "8"]
        self.assertEqual(bench.parse_args(base).packets, [1])
        for extra in [
            ["--rows", "0"],
            ["--packets", "0"],
            ["--budget", str(2**31)],
            ["--holdout", "7"],
            ["--repeat", "0"],
        ]:
            with (
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                bench.parse_args(base + extra)
            self.assertIn("error:", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
