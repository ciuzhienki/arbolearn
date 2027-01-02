"""Check the solved labels and player conventions of both Othello adapters."""

import unittest

import jax
import jax.numpy as jnp
import neural_bench as bench
import numpy as np
import othello_net as net


class NeuralBenchTest(unittest.TestCase):
    def test_multiple_depths_keep_one_dataset_and_default_to_unrestricted(self):
        args = ["cpu", "directory"]
        self.assertEqual(bench.parse_args(args).max_depth, [0])
        depths = ["--max-depth", "1", "--max-depth", "2", "--max-depth", "0"]
        self.assertEqual(bench.parse_args(args + depths).max_depth, [1, 2, 0])

    def test_holdout_rejects_repeated_training_positions(self):
        root = net.ENV.init(jax.random.key(42))
        child = net.ENV.step(root, root.legal_action_mask.argmax())
        train = root.observation[None]
        bench.check_split(train, child.observation[None])
        with self.assertRaisesRegex(ValueError, "overlap"):
            bench.check_split(train, jnp.stack([child.observation, root.observation]))

    def test_paired_timing_checks_moves_even_when_both_hit_the_target(self):
        legal = np.array([[True, True, False], [False, True, True]])
        same = np.array([[1, 2], [1, 2]])
        other = np.array([[0, 2], [0, 2]])
        names = ("arbolearn_jax", "original_jax")
        bench.check_moves(names, [same, same], legal, paired=True)
        bench.check_moves(names, [same, other], legal, paired=False)
        with self.assertRaisesRegex(RuntimeError, "1 of 2"):
            bench.check_moves(names, [same, other], legal, paired=True)
        for bad in [-1, 2, 3]:
            illegal = same.copy()
            illegal[:, 0] = bad
            with self.assertRaisesRegex(RuntimeError, "illegal"):
                bench.check_moves(names, [same, illegal], legal, paired=False)
        with self.assertRaisesRegex(RuntimeError, "inconsistent"):
            bench.check_moves(
                names, [same, np.stack([same[0], other[0]])], legal, paired=True
            )

    def test_solved_edges_are_negated_only_for_children(self):
        # Artificial utilities distinguish the actions on the symmetric opening.
        position = {"moves": [], "values": [(19, -1), (26, 1), (37, 1), (44, 0)]}
        roots, best, scores = net.dataset([position])
        np.testing.assert_array_equal(np.flatnonzero(best[0]), [26, 37])
        _, values = net.value_examples(roots, scores, "roots")
        np.testing.assert_array_equal(values, [1])
        observations, values = net.value_examples(roots, scores, "children")
        np.testing.assert_array_equal(values, [1, -1, -1, 0])
        self.assertEqual(observations.shape[0], 4)
        with self.assertRaisesRegex(ValueError, "legal moves"):
            net.dataset([{**position, "values": position["values"][:-1]}])

    def test_adapters_agree_on_moves_passes_and_terminal_rewards(self):
        # Following the first legal move reaches both a pass and a terminal.
        def play(state, _):
            action = state.legal_action_mask.argmax()
            child = net.ENV.step(state, action)
            return child, (state, action, child.terminated & ~state.terminated)

        key = jax.random.key(42)
        _, (states, actions, terminal) = jax.lax.scan(
            play, net.ENV.init(key), None, length=128
        )
        passing = (actions == 64) & ~states.terminated
        self.assertTrue(passing.any() & terminal.any())
        rows = jnp.array([0, passing.argmax(), terminal.argmax()])
        state = jax.tree.map(lambda x: x[rows], states)
        params = net.initialize(4, 1)
        ours = bench.recurrent(params, key, state, actions[rows])
        other, child = bench.mctx_recurrent(params, key, actions[rows], state)
        np.testing.assert_array_equal(child.terminated, [False, False, True])
        np.testing.assert_array_equal(other.discount, [-1.0, -1.0, 0.0])
        self.assertFalse(ours.child.legal[-1].any())
        self.assertFalse(ours.child.priors[~ours.child.legal].any())
        parent = state.current_player
        returns = ours.reward + ours.discount[:, None] * ours.child.value
        np.testing.assert_allclose(
            returns[jnp.arange(len(rows)), parent],
            other.reward + other.discount * other.value,
        )
        np.testing.assert_array_equal(returns[-1], child.rewards[-1])


if __name__ == "__main__":
    unittest.main()
