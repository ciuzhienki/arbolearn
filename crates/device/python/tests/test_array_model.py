"""Validation, slicing, and recovery of vectorized host models."""

import unittest

from arbolearn_native import ArrayExpansion, ArrayPrediction, ArrayTransition, Recurrent

try:
    import numpy as np
except ImportError:
    np = None


def start(n=1):
    return ArrayPrediction(
        np.arange(2 * n, dtype=np.float32).reshape(n, 2),
        np.zeros(n, np.int32),
        np.zeros((n, 1), np.float32),
        np.ones((n, 2), np.bool_),
        np.ones((n, 2), np.float32),
    )


def terminal(action=(0,)):
    n = len(action)
    node = start(n)._replace(legal=np.zeros((n, 2), np.bool_))
    return ArrayTransition(
        node, np.asarray(action, np.float32)[:, None], np.zeros(n, np.float32)
    )


@unittest.skipIf(np is None, "NumPy is not installed")
class Columns(unittest.TestCase):
    def test_initial_shape_and_types(self):
        p = start()
        for field, bad in [
            ("state", np.zeros((1, 2), complex)),
            ("state", np.full((1, 2), None, object)),
            ("player", np.array([True])),
            ("player", np.array([0.0])),
            ("legal", np.zeros((1, 2), np.int8)),
            ("chance", np.zeros(1, np.int8)),
            ("value", np.zeros((1, 1), bool)),
            ("priors", np.zeros((1, 2), complex)),
        ]:
            with self.subTest(field=field, bad=bad), self.assertRaises(TypeError):
                Recurrent.from_columns(p._replace(**{field: bad}), lambda _: None)
        for invalid in [
            start(0),
            p._replace(state=np.array(0.0)),
            p._replace(player=np.zeros((1, 1), int)),
            p._replace(player=np.zeros(2, int)),
            p._replace(value=np.zeros(1)),
            p._replace(value=np.zeros((1, 0))),
            p._replace(legal=np.ones(2, bool)),
            p._replace(priors=np.zeros((1, 3))),
            p._replace(chance=np.zeros((1, 1), bool)),
            p._replace(legal=np.zeros((1, 0), bool), priors=np.zeros((1, 0))),
            p._replace(player=np.array([1 << 32], np.int64)),
            p._replace(player=np.array([(1 << 64) - 1], np.uint64)),
            p._replace(player=np.array([-1], np.int8)),
            p._replace(player=np.array([1], np.uint8)),
            p._replace(value=np.array([[np.nan]])),
            p._replace(priors=np.array([[-1, 1]], np.int8)),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Recurrent.from_columns(invalid, lambda _: None, chance=True)
        for fn, kw in [(None, {}), (int, {"chance": 1}), (int, {"cache": 1})]:
            with self.assertRaises(TypeError):
                Recurrent.from_columns(p, fn, **kw)

    def test_padded_state_cache(self):
        state = start()._replace(state=np.zeros((1, 2), dtype=np.longdouble))
        if state.state.itemsize <= 10 or np.finfo(state.state.dtype).nmant != 63:
            self.skipTest("extended precision is not padded on this platform")
        Recurrent.from_columns(state, lambda _: None)
        with self.assertRaisesRegex(TypeError, "padded"):
            Recurrent.from_columns(state, lambda _: None, cache=True)

    def test_invalid_reply(self):
        t = terminal()
        node = t.child
        for reply in [
            None,
            t._replace(child=node._replace(state=np.zeros((1, 2), np.float64))),
            t._replace(reward=np.zeros((1, 1), bool)),
            t._replace(discount=np.zeros(1, complex)),
        ]:
            with self.subTest(reply=reply), self.assertRaises(TypeError):
                Recurrent.from_columns(start(), lambda _, r=reply: r).search(
                    [0], budget=1
                )
        for reply in [
            terminal([]),
            terminal([0, 0]),
            t._replace(child=node._replace(state=np.zeros((1, 3), np.float32))),
            t._replace(child=node._replace(value=np.zeros((1, 2)))),
            t._replace(child=node._replace(legal=np.zeros((1, 3), bool))),
            t._replace(child=node._replace(chance=np.ones(1, bool))),
            t._replace(child=node._replace(player=np.array([1 << 32], np.uint64))),
            t._replace(reward=np.zeros(1)),
            t._replace(reward=np.zeros((1, 2))),
            t._replace(reward=np.array([[np.inf]])),
            t._replace(discount=np.zeros((1, 1))),
            t._replace(discount=np.array([2], np.uint8)),
            t._replace(discount=np.array([-1], np.int8)),
            t._replace(discount=np.array([np.nan])),
        ]:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                Recurrent.from_columns(start(), lambda _, r=reply: r).search(
                    [0], budget=1
                )

    def test_noncontiguous_and_mixed_dtypes(self):
        states = np.arange(12, dtype=np.int16).reshape(3, 4)[::-2, ::-2]
        roots = [0, 1, 0]
        initial = ArrayPrediction(
            states,
            np.array([1, 99, 0], np.uint8)[::-2],
            np.array([[0.0, np.nan, 0.0]] * 2, np.float64)[:, ::2],
            np.ones((3, 3), bool)[::2, ::2],
            np.array([[1, -1, 1]] * 2, np.int16)[:, ::2],
            np.broadcast_to(False, (2,)),
        )

        def expand(batch):
            self.assertIsInstance(batch, ArrayExpansion)
            n, action = len(batch.action), batch.action.astype(np.int32)
            self.assertEqual(batch.state.dtype, np.int16)
            np.testing.assert_array_equal(
                batch.state, states[np.asarray(roots)[batch.row]]
            )
            child = ArrayPrediction(
                np.broadcast_to(np.array([7, 8], np.int16), (n, 2)),
                np.broadcast_to(np.int8(0), (n,)),
                np.broadcast_to(np.float16(0.0), (n, 2)),
                np.broadcast_to(False, (n, 2)),
                np.broadcast_to(np.uint8(0), (n, 2)),
            )
            reward = np.stack([1 - action, action])[::-1].T
            return ArrayTransition(child, reward, np.broadcast_to(np.uint8(0), (n,)))

        for cache in (False, True):
            model = Recurrent.from_columns(initial, expand, cache=cache)
            answer = model.search(roots, budget=16)
            self.assertEqual(answer.action, [1, 0, 1])
            self.assertEqual(answer.visits[0], answer.visits[2])

    def test_failed_batch_discards_partial_predictions_and_cached_edges(self):
        class Boom(Exception):
            pass

        for cache in (False, True):
            wrong = start()._replace(state=np.zeros((1, 2), np.float64))
            errors = iter(
                [
                    None,
                    Boom("mid-search"),
                    terminal([]),
                    terminal()._replace(child=wrong),
                ]
            )
            calls = []

            def expand(batch, calls=calls, errors=errors):
                calls.append(len(batch.action))
                fault = next(errors, None)
                if isinstance(fault, Exception):
                    raise fault
                return terminal(batch.action) if fault is None else fault

            model = Recurrent.from_columns(start(), expand, cache=cache)
            with self.assertRaisesRegex(Boom, "mid-search"):
                model.search([0], budget=16)
            for root, exc in [(0, ValueError), (0, TypeError), (1, ValueError)]:
                with self.assertRaises(exc):
                    model.search([root], budget=16)
            self.assertEqual(model.search([0], budget=16).action, [1])
            self.assertEqual(calls, [1] * 6)

    def test_state_blocks_keep_exact_bytes_across_boundaries(self):
        # Cover multiple backing allocations, an incomplete final block, and individually stored states.
        roots = list(range(155))
        for width in (3, 999, 1024, 1025, 65537):
            state = np.zeros((len(roots), width), np.uint8)
            state[:, 0] = roots
            state[:, -1] = 7

            def expand(batch, state=state):
                expected = state[batch.row].copy()
                if batch.visit.min() > 1:
                    self.assertTrue(np.all(batch.state[:, -1] > 7))
                np.testing.assert_array_equal(batch.state[:, :-1], expected[:, :-1])
                child = batch.state.copy()
                child[:, -1] += 1
                pred = start(len(child))._replace(state=child)
                return ArrayTransition(
                    pred, np.zeros((len(child), 1)), np.ones(len(child))
                )

            model = Recurrent.from_columns(
                start(len(roots))._replace(state=state), expand, workers=4
            )
            out = model.search(roots, budget=4)
            self.assertEqual(list(map(sum, out.visits)), [4] * len(roots))

    def test_mask_before_subtracting_logits(self):
        low = -np.inf
        mask = [
            [True, False, True],
            [True, True, False],
            [False] * 3,
            [True, True, True],
        ]
        values = [
            [0.0, np.nan, -1.0],
            [low, low, np.inf],
            [np.nan] * 3,
            [np.finfo(float).max, low, -np.finfo(float).max],
        ]
        p = start(len(mask))

        def make(mask, values):
            return ArrayPrediction.from_logits(p.state, p.player, p.value, mask, values)

        with np.errstate(all="raise"):
            node = make(mask, values)
        np.testing.assert_array_equal(
            node.priors,
            [[1.0, 0.0, np.exp(-1.0)], [0.0] * 3, [0.0] * 3, [1.0, 0.0, 0.0]],
        )
        for bad in [np.nan, np.inf]:
            with self.assertRaises(ValueError):
                make([[True]], [[bad]])
        for bad in [[], [True], [[], []], [[True, False]]]:
            with self.assertRaises(ValueError):
                make(np.array(bad, bool), [[1.0]])
        for flags, scores in [([[1]], [[0.0]]), ([[True]], [[1j]])]:
            with self.assertRaises(TypeError):
                make(flags, scores)

        # An all-negative-infinity row remains legal and falls back to uniform, unlike the empty row.
        def expand(batch):
            return ArrayTransition(
                node._replace(
                    state=node.state[batch.row],
                    player=node.player[batch.row],
                    value=node.value[batch.row],
                    legal=np.zeros((len(batch.action), 3), bool),
                    priors=node.priors[batch.row],
                ),
                np.zeros((len(batch.action), 1)),
                np.zeros(len(batch.action)),
            )

        result = Recurrent.from_columns(node, expand).search([0, 1, 2, 3], budget=2)
        self.assertEqual(result.visits[1], [1, 1, 0])
        self.assertEqual(result.action[2], -1)

    def test_state_record_schema_checks_each_array_and_recovers(self):
        one = np.ones((1, 2), dtype=np.float32)
        state = {"x": [one, None], "index": (np.array([3], dtype=np.int64),)}
        root = start()._replace(state=state)
        with self.assertRaises(TypeError):
            Recurrent.from_columns(root, lambda _: None, structured=1)
        for invalid in [
            None,
            {},
            {"a": (), "b": None},
            [one, one[:0]],
            (one, np.ones(2)),
            [np.array(1)],
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Recurrent.from_columns(
                    root._replace(state=invalid), lambda _: None, structured=True
                )
        for invalid in [np.full((1,), None, object), np.zeros((1,), complex)]:
            with self.assertRaises(TypeError):
                Recurrent.from_columns(
                    root._replace(state={"x": invalid}), lambda _: None, structured=True
                )

        def expand(_):
            t = terminal()
            return t._replace(child=t.child._replace(state=current))

        model = Recurrent.from_columns(root, expand, structured=True, cache=True)
        for invalid in [
            {"x": [one, None]},
            {"other": [one, None], "index": state["index"]},
            state | {"x": (one, None)},
            state | {"index": [state["index"][0]]},
            state | {"x": [one, one]},
            state | {"x": [one.astype(np.float64), None]},
            state | {"x": [[one], None]},
        ]:
            current = invalid
            with self.assertRaises(TypeError):
                model.search([0], budget=1)
        current = state | {"x": [one.T, None]}
        with self.assertRaises(ValueError):
            model.search([0], budget=1)
        current = dict(reversed(state.items()))
        self.assertEqual(sum(model.search([0], budget=1).visits[0]), 1)
