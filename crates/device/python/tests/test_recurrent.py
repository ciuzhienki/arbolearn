"""Opaque state handles, callback boundary checks, and table compatibility."""

import gc
import math
import os
import threading
import unittest
import weakref

from arbolearn_native import (
    ArrayExpansion,
    ArrayPrediction,
    ArrayTransition,
    Expansion,
    F32Table,
    Prediction,
    Recurrent,
    Table,
    Transition,
)

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

try:
    import numpy as np
except ImportError:
    np = None


def start():
    return Prediction({"remaining": 4}, 0, [0.0], [1.0, 1.0])


def final(payoff=1.0):
    return Transition(Prediction(None, 0, [0.0], [None, None]), [payoff], 0.0)


def cycle():
    # 0 (player 0) -> 2 (chance) -> 1 (player 1) -> 0. Slot 1 always ends at 3.
    nodes = [
        Prediction(0, 0, [-0.25, 0.5], [0.75, 0.25]),
        Prediction(1, 1, [0.5, -0.5], [0.625, 0.375]),
        Prediction(2, 0, [0.75, 0.25], [0.75, 0.25], chance=True),
        Prediction(3, 0, [0.0, 0.0], [None, None]),
    ]
    child = [[2, 3], [0, 3], [1, 3], [3, 3]]
    reward = [[[s / 4, (2 - a) / 4] for a in range(2)] for s in range(4)]
    table = Table(
        n._asdict()
        | {"legal": [p is not None for p in n.priors], "discount": [0.5, 0.5]}
        | {"child": child[n.state], "reward": reward[n.state]}
        for n in nodes
    )
    return nodes, child, reward, table


class Materialize(unittest.TestCase):
    def test_cyclic_model_materialized_once_on_cpu_or_cuda(self):
        nodes, child, reward, expected = cycle()
        seen = []

        def expand(requests):
            self.assertTrue(0 < len(requests) <= 2)
            for q in requests:
                self.assertEqual(q.visit, 0)
                s, a = q.state, q.action
                seen.append((s, a))
                yield Transition(nodes[child[s][a]], reward[s][a], 0.5)

        starts = [0, 0, 3]
        model = Recurrent([nodes[i] for i in starts], expand, key=int, chance=True)
        cuda = 0 if TEST_CUDA else None
        table = model.materialize(5, batch_limit=2, cuda=cuda)
        self.assertIsInstance(table, Table)
        edges = [(s, a) for s in range(3) for a in range(2)]
        self.assertCountEqual(seen, edges)
        compact = []
        for on in (False, True):
            seen.clear()
            built = model.materialize_f32(5, batch_limit=2, cuda=cuda, compensated=on)
            self.assertIsInstance(built, F32Table)
            self.assertCountEqual(seen, edges)
            compact.append((built, table.to_f32(compensated=on)))
        indices = [0, 2, 1, 0]
        for budget in (0, 1, 32, 128):
            options = {"budget": budget, "trace_decay": 0.5, "row_seeds": [1, 2, 3, 4]}
            for built, converted in compact:
                self.assertEqual(
                    built.search(indices, **options),
                    converted.search(indices, **options),
                )
            direct = expected.search([starts[i] for i in indices], **options)
            result = table.search(indices, **options)
            self.assertEqual(direct.action, result.action)
            self.assertEqual(direct.visits, result.visits)
            for row, reference in zip(result.value, direct.value, strict=True):
                for v, w in zip(row, reference, strict=True):
                    self.assertAlmostEqual(v, w, places=12)
        snapshot = table.search([0, 1], budget=16, targets_for=0)
        self.assertEqual(snapshot.shape, (2, 2))
        self.assertCountEqual(seen, edges)

    def test_limit_collision_and_model_failure_are_recoverable(self):
        failed = True

        def expand(batch):
            if failed:
                raise LookupError("invalid move")
            return [final(float(q.action)) for q in batch]

        no_key = Recurrent([start()], expand)
        with self.assertRaisesRegex(ValueError, "key"):
            no_key.materialize(4)
        model = Recurrent([start()], expand, key=lambda s: s["remaining"])
        with self.assertRaisesRegex(LookupError, "invalid move"):
            model.materialize(2)
        failed = False
        with self.assertRaisesRegex(ValueError, "limit"):
            model.materialize(1)
        with self.assertRaises(TypeError):
            model.materialize(True)
        with self.assertRaises(ValueError):
            model.materialize(2, batch_limit=0)
        self.assertEqual(
            model.materialize(2, workers=2).search([0], budget=8).action, [1]
        )
        other = start()._replace(value=[1.0])
        collision = Recurrent([start(), other], expand, key=lambda _: 7)
        with self.assertRaisesRegex(ValueError, "inconsistent predictions"):
            collision.materialize(4)

    def test_single_precision_checks_the_original_predictions_and_surfaces_failures(
        self,
    ):
        root = start()._replace(value=[1.0])
        adjacent = root._replace(value=[math.nextafter(1.0, 2.0)])
        model = Recurrent([root, adjacent], lambda _: (), key=lambda _: 0)
        with self.assertRaisesRegex(ValueError, "inconsistent predictions"):
            model.materialize_f32(4)
        with self.assertRaises(TypeError):
            model.materialize_f32(2, compensated=None)

        def fail(_):
            raise LookupError("incomplete expansion")

        with self.assertRaisesRegex(LookupError, "incomplete expansion"):
            Recurrent([root], fail, key=lambda _: 0).materialize_f32(3)
        model = Recurrent([root], lambda qs: [final(1e60) for _ in qs], key=lambda _: 1)
        with self.assertRaises(ValueError):
            model.materialize_f32(2)
        self.assertIsInstance(model.materialize(2), Table)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_structured_columns_keep_all_state_bytes(self):
        def estimate(bits):
            b = len(bits)
            return ArrayPrediction(
                {"slot": bits, "meta": (None, np.full(b, -0.0))},
                np.zeros(b, dtype=np.int32),
                np.zeros((b, 1)),
                np.ones((b, 2), dtype=bool),
                np.ones((b, 2)),
            )

        seen = []
        high = 2**63 + 10

        def expand(batch):
            bits = batch.state["slot"]
            seen.extend(zip(bits.tolist(), batch.action.tolist(), strict=True))
            self.assertTrue(np.all(np.signbit(batch.state["meta"][1])))
            child = estimate(np.bitwise_xor(bits, np.uint64(1)))
            return ArrayTransition(
                child,
                ((bits & 1) == batch.action).astype(float)[:, None],
                np.full(len(bits), 0.5),
            )

        model = Recurrent.from_columns(
            estimate(np.array([high], dtype=np.uint64)),
            expand,
            cache=True,
            structured=True,
        )
        table = model.materialize(2)
        self.assertCountEqual(
            seen, [(high, 0), (high, 1), (high + 1, 0), (high + 1, 1)]
        )
        self.assertEqual(model.search([0], budget=17), table.search([0], budget=17))
        seen.clear()
        compact = model.materialize_f32(2, batch_limit=1)
        self.assertCountEqual(
            seen, [(high, 0), (high, 1), (high + 1, 0), (high + 1, 1)]
        )
        self.assertEqual(
            compact.search([0], budget=17), table.to_f32().search([0], budget=17)
        )


class Callbacks(unittest.TestCase):
    def test_terminal_cache_and_root_statistics(self):
        initial = start()
        batches = []

        def expand(batch):
            for q in batch:
                self.assertIsInstance(q, Expansion)
                self.assertIs(q.state, initial.state)
            batches.append(batch)
            return (final(q.action) for q in batch)

        model = Recurrent([initial, final().child], expand)
        roots = [1, 0, 0, 0]
        options = {"budget": 512, "row_budgets": [2, 512, 3, 0]}
        result = model.search(roots, **options)
        self.assertEqual([[q.row for q in b] for b in batches], [[1, 2], [1, 2]])
        self.assertEqual([q.visit for batch in batches for q in batch], [0, 0, 1, 1])
        self.assertEqual([sum(row) for row in result.visits], [0, 512, 3, 0])
        self.assertEqual(result.action[:3], [-1, 1, 1])
        snapshot = model.search([0], budget=16, targets_for=0)
        self.assertEqual(snapshot.targets(), ([[0.0, 1.0]], [1.0]))
        self.assertEqual(
            snapshot.vtrace([[3.0]], [[0.0]], [[1]], [[1.0]]).run(), [[3.0]]
        )
        if np is not None:
            arrays = model.search(roots, arrays=True, **options)
            for a, b in zip(result, arrays, strict=True):
                np.testing.assert_array_equal(a, b)
                self.assertFalse(b.flags.writeable)

    def test_batches_keep_python_exceptions_and_cardinality(self):
        class PredictionFailed(Exception):
            pass

        def fail(_):
            raise PredictionFailed("retry this batch")

        with self.assertRaisesRegex(PredictionFailed, "retry this batch"):
            Recurrent([start()], fail).search([0], budget=2)
        for size in (0, 2):
            with self.assertRaisesRegex(ValueError, "expected 1 predictions"):
                Recurrent([start()], lambda _, n=size: [final()] * n).search(
                    [0], budget=1
                )

    def test_malformed_states_and_replies(self):
        for value in [start()._replace(player=True), start()._replace(chance=1), 0]:
            with self.assertRaises(TypeError):
                Recurrent([value], lambda _: [])
        for invalid in [
            [],
            [start()._replace(player=-1)],
            [start()._replace(priors=[])],
            [start(), start()._replace(value=[1.0, 2.0])],
        ]:
            with self.assertRaises(ValueError):
                Recurrent(invalid, lambda _: [])
        for bad in [
            final(math.inf),
            final()._replace(discount=1.1),
            final()._replace(child=start()._replace(priors=[-1.0, 1.0])),
            final()._replace(child=start()._replace(chance=True)),
        ]:
            with self.assertRaises(ValueError):
                Recurrent([start()], lambda _, x=bad: [x]).search([0], budget=1)
        with self.assertRaises(TypeError):
            Recurrent([start()], lambda _: [None]).search([0], budget=1)
        with self.assertRaises(TypeError):
            Recurrent([start()], None)
        with self.assertRaises(TypeError):
            Recurrent([start()], lambda _: [], chance=1)

    def test_deterministic_cache_shares_only_predictions(self):
        seen = set()

        def expand(batch):
            self.assertTrue(batch)
            for q in batch:
                pair = (q.state["remaining"], q.action)
                self.assertNotIn(pair, seen)
                seen.add(pair)
                yield final(q.action)

        def key(s):
            return s["remaining"]

        model = Recurrent([start(), start()], expand, key=key)
        rows = [0, 1] * 8
        options = {"budget": 64, "row_budgets": list(range(16))}
        expected = Recurrent([start()], lambda b: [final(q.action) for q in b])
        result = expected.search([0] * 16, **options)
        for _ in range(2):
            seen.clear()
            self.assertEqual(model.search(rows, **options), result)
            self.assertEqual(seen, {(4, 0), (4, 1)})
        seen.clear()
        self.assertEqual(model.search([0], budget=32, targets_for=0).values(), [1.0])
        for bad in [None, True, -1, 2**64, "x"]:
            with self.assertRaises((TypeError, ValueError)):
                Recurrent([start()], expand, key=lambda _, v=bad: v)
        with self.assertRaises(TypeError):
            Recurrent([start()], expand, key=False)

    def test_rejected_batch_does_not_poison_next_search(self):
        attempts = []

        def predict(batch):
            attempts.append(len(batch))
            return [] if len(attempts) == 1 else [final(q.action) for q in batch]

        model = Recurrent([start()], predict)
        with self.assertRaises(ValueError):
            model.search([0], budget=16)
        with self.assertRaises(ValueError):
            model.search([1], budget=16)
        self.assertEqual(model.search([0], budget=16).action, [1])
        self.assertEqual(attempts, [1, 1, 1])

    def test_cycles_through_states_and_callable_are_collectible(self):
        class Owner:
            def expand(self, _):
                return [final()]

        owner = Owner()
        ref = weakref.ref(owner)
        owner.model = Recurrent([start()._replace(state=owner)], owner.expand)
        del owner
        gc.collect()
        self.assertIsNone(ref())

    def test_two_player_chance_cycle_matches_table(self):
        nodes, child, reward, table = cycle()
        edges = []

        def expand(batch):
            edges.extend((q.row, q.state, q.action) for q in batch)
            return [
                Transition(nodes[child[s][a]], reward[s][a], 0.5) for s, a, *_ in batch
            ]

        model = Recurrent(nodes[:2], expand, chance=True)
        roots = [0, 1, 1, 0]
        options = {"budget": 64, "row_budgets": [0, 1, 7, 64], "row_seeds": range(4)}
        want = table.search(roots, **options)
        self.assertEqual(model.search(roots, **options), want)
        # A repeated edge within one row proves that its tree re-entered the cycle.
        self.assertGreater(len(edges), len(set(edges)))
        edges.clear()
        cached = Recurrent(nodes[:2], expand, chance=True, key=int)
        self.assertEqual(cached.search(roots, **options), want)
        pairs = [(s, a) for _, s, a in edges]
        self.assertEqual(len(pairs), len(set(pairs)))
        for impl in (model, cached):
            self.assertEqual(
                impl.search(roots, actions_only=True, **options), want.action
            )

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_columns_chance_cycle_matches_table(self):
        ids = 2**62 + np.arange(4, dtype=np.int64)
        self.assertEqual(set(ids.astype(np.float64)), {2.0**62})
        nodes, child, reward, table = cycle()
        child, reward = np.asarray(child), np.asarray(reward)
        legal = np.array([[p is not None for p in n.priors] for n in nodes])
        columns = (
            ids,
            np.array([n.player for n in nodes]),
            np.array([n.value for n in nodes]),
            legal,
            np.array([[p or 0.0 for p in n.priors] for n in nodes]),
            np.array([bool(n.chance) for n in nodes]),
        )
        edges = []

        def at(s):
            return ArrayPrediction(*(column[s] for column in columns))

        def expand(q):
            self.assertIsInstance(q, ArrayExpansion)
            for array in q:
                self.assertFalse(array.flags.writeable)
            self.assertEqual(q.state.dtype, ids.dtype)
            self.assertEqual(q.visit.shape, q.state.shape)
            s, a = q.state - 2**62, q.action
            edges.extend(zip(q.row.tolist(), s.tolist(), a.tolist(), strict=True))
            return ArrayTransition(at(child[s, a]), reward[s, a], np.full(len(s), 0.5))

        roots = [0, 1, 1, 0]
        options = {"budget": 64, "row_budgets": [0, 1, 7, 64], "row_seeds": range(4)}
        want = table.search(roots, **options)
        for cache in (False, True):
            edges.clear()
            model = Recurrent.from_columns(at([0, 1]), expand, chance=True, cache=cache)
            self.assertEqual(model.search(roots, **options), want, f"{cache=}")
            if cache:  # All rows share one call per (state, action).
                self.assertEqual(len(edges), len({(s, a) for _, s, a in edges}))
            else:  # Rows 1 to 3 expand separate trees, and one re-enters the cycle.
                self.assertEqual({row for row, _, _ in edges}, {1, 2, 3})
                self.assertGreater(len(edges), len(set(edges)))

            options_live = {"budget": 64, "row_seeds": range(4)}
            trees = model.search(roots, **options_live, retain_tree=True)
            frozen = table.search(roots, **options_live, retain_tree=True)
            edges.clear()
            for player in [1, 0]:
                self.assertEqual(
                    trees.revalue(player=player).targets(epsilon=0.25),
                    frozen.revalue(player=player).targets(epsilon=0.25),
                )
            self.assertFalse(edges)

    def test_large_batch_keeps_callbacks_on_caller_and_in_order(self):
        nodes, child, reward, table = cycle()
        thread = threading.get_ident()
        roots = [0, 1] * 133
        sizes = [i % 27 for i in range(len(roots))]
        opts = {"budget": 27, "row_budgets": sizes, "row_seeds": range(len(roots))}
        answer = table.search(roots, **opts)
        for workers in [1, 4]:
            calls = []

            def expand(batch, calls=calls):
                self.assertEqual(threading.get_ident(), thread)
                calls.append([(q.row, q.visit, q.action) for q in batch])
                return [
                    Transition(nodes[child[s][a]], reward[s][a], 0.5)
                    for s, a, *_ in batch
                ]

            model = Recurrent(nodes[:2], expand, chance=True, workers=workers)
            self.assertEqual(model.search(roots, **opts), answer)
            if workers == 1:
                reference = calls
            else:
                self.assertEqual(calls, reference)
        with self.assertRaises(ValueError):
            Recurrent(nodes, expand, workers=0)
        with self.assertRaises(TypeError):
            Recurrent(nodes, expand, workers=True)
