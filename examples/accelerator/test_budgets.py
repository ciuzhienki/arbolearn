"""Check independent visit budgets and reuse of a fixed-shape executable."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax import Transition, search
from arbolearn_jax._policy import (
    _candidate_limit,
    _eliminations,
    _row_candidates,
    _row_limits,
    _row_schedule,
)
from take_away import play, predict

_MOVES = 9
_PLAY = partial(play, moves=_MOVES)


def _chance(prediction):
    stones, _ = prediction.state
    weights = (1 + jnp.arange(_MOVES, dtype=jnp.int32) % 4).astype(jnp.float32)
    return prediction._replace(
        chance=stones % 3 == 1, priors=prediction.priors * weights
    )


def _random_play(*args):
    step = _PLAY(*args)
    return step._replace(child=_chance(step.child))


def _root():
    stones = jnp.array([0, 1, 19, 14, 13, 17, 9, 16, 6, 2, 10, 27], jnp.int32)
    return predict(stones, stones % 2, _MOVES)


class BudgetTest(unittest.TestCase):
    def test_each_cut_matches_scalar_schedule(self):
        ceiling = 2**31 - 2
        for limit in (4, 17, 128):
            counts = np.array([*range(257), 511, 1024, 65537, ceiling], np.int32)
            expected = [min(limit, _candidate_limit(int(n))) for n in counts]
            np.testing.assert_array_equal(_row_candidates(counts, limit), expected)
            widths, budgets = np.meshgrid(np.arange(limit + 1, dtype=np.int32), counts)
            widths, budgets = widths.ravel(), budgets.ravel()
            cuts = _row_schedule(
                jnp.asarray(widths), limit, ceiling, jnp.asarray(budgets)
            )
            table = np.empty(cuts.shape, np.int32)
            table[:] = (-1, limit)
            for i, (width, count) in enumerate(zip(widths, budgets, strict=True)):
                row = _eliminations(int(width), int(count))
                if row:
                    table[i, : len(row)] = row
            np.testing.assert_array_equal(cuts, table)
        for limit, ceiling in [(1, 100), (2, 1024), (100, 3)]:
            self.assertIsNone(_row_schedule(None, limit, ceiling, None))

    def test_limits_validate_and_clip_before_conversion(self):
        values = jnp.array([0, 11, 2**32 - 1], jnp.uint32)
        np.testing.assert_array_equal(_row_limits(values, 3, 17), [0, 11, 17])
        values = jnp.array([-1, 9, 127], jnp.int8)
        np.testing.assert_array_equal(_row_limits(values, 3, 200), [0, 9, 127])
        root = _root()
        for invalid in (
            7,
            jnp.ones((12, 1), jnp.int32),
            jnp.zeros(11, jnp.int32),
            jnp.ones(12),
            jnp.zeros(12, jnp.bool_),
        ):
            with self.assertRaisesRegex(ValueError, "row_budgets"):
                search(
                    root, None, jax.random.key(7), _PLAY, budget=9, row_budgets=invalid
                )

    def test_separate_searches_agree(self):
        counts = np.array([19, 19, 0, 5, 19, 19, 5, 5, 19, 0, 19, 5], np.int32)
        for chance, options in [
            (False, {"candidates": None, "max_depth": 1, "gumbel_scale": 0.7}),
            (False, {"candidates": 7, "max_depth": 1}),
            (False, {"candidates": None, "rule": "puct"}),
            (True, {"candidates": 7, "max_depth": 2, "transform": "gumbel"}),
            (True, {"candidates": 0, "rule": "uct"}),
        ]:
            with self.subTest(chance=chance, **options):
                root = _chance(_root()) if chance else _root()
                args = root, None, jax.random.key(17), _random_play if chance else _PLAY
                actual = search(*args, budget=24, row_budgets=counts, **options)
                totals = counts.copy()
                totals[: 1 if chance else 2] = 0
                np.testing.assert_array_equal(actual.visits.sum(-1), totals)
                for count in np.unique(counts):
                    rows = counts == count
                    expected = search(*args, budget=int(count), **options)
                    for name, x, y in zip(
                        actual._fields, actual, expected, strict=True
                    ):
                        lhs, rhs = np.asarray(x)[rows], np.asarray(y)[rows]
                        if name in ("action", "visits"):
                            np.testing.assert_array_equal(lhs, rhs, err_msg=name)
                        else:
                            np.testing.assert_allclose(
                                lhs, rhs, rtol=2e-5, atol=1e-6, err_msg=name
                            )

    def test_finished_rows_keep_their_child_returns(self):
        # Both roots have outgoing links after one visit. The first row must never follow its link again, even during a descent by the second row.
        root = predict(jnp.array([4, 4]), jnp.zeros(2, jnp.int32))
        values = jnp.array([[0.5, -0.5], [0.25, -0.25]], jnp.float32)
        root = root._replace(value=values, chance=jnp.array([False, True]))

        def play_again(params, key, state, action):
            del params, key, action
            return Transition(
                root._replace(state=state),
                jnp.zeros_like(values),
                jnp.ones(2, jnp.float32),
            )

        for depth in (2, None):
            with self.subTest(depth=depth):
                result = search(
                    root,
                    None,
                    jax.random.key(0),
                    play_again,
                    candidates=1,
                    max_depth=depth,
                    budget=4,
                    row_budgets=jnp.array([1, 4]),
                )
                np.testing.assert_array_equal(result.visits[0], [1, 0])
                np.testing.assert_array_equal(result.qvalues[0, 0], values[0])
                np.testing.assert_array_equal(result.value[0], values[0])

    def test_reuse_executable(self):
        root = _root()

        @jax.jit
        def run(root, counts):
            return search(
                root,
                None,
                jax.random.key(3),
                _PLAY,
                candidates=None,
                budget=32,
                row_budgets=counts,
            )

        counts = jnp.array([32, 32, -1, 0, 1, 2, 3, 4, 6, 9, 32, 65], jnp.int32)
        compiled = run.lower(root, counts).compile()
        first = compiled(root, counts)
        np.testing.assert_array_equal(
            first.visits.sum(-1), [0, 0, 0, 0, 1, 2, 3, 4, 6, 9, 32, 32]
        )
        empty = compiled(root, jnp.zeros_like(counts))
        no_search = search(
            root,
            None,
            jax.random.key(3),
            _PLAY,
            candidates=None,
            budget=0,
            row_budgets=counts,
        )
        for x, y in zip(empty, no_search, strict=True):
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    unittest.main()
