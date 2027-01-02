"""Check the installed recurrent model without numerical Python packages."""

import math
import os
import unittest
from importlib.util import find_spec

from arbolearn_native import Latent, LatentBatch, LatentNetwork

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


def weights(gated=False):
    encoder = [1, 1, 1, -1, 0.5, 0]
    if gated:
        # Constant gate logit 1 cancels the fixed offset. Every update mixes 50/50.
        encoder = [v for x in encoder for v in (x, 0)]
        encoder[-1] = 1
    dynamics = [1, 1, -1, 0]
    prediction = [-1, 1, 1, -2, 2, 0, 0] + [0] * 7
    return {
        "features": 1,
        "hidden": 1,
        "actions": 2,
        "gated": gated,
        "data": encoder + dynamics + prediction,
    }


def roots():
    return [
        {"initial": [1.0], "actions": [1, 0]},
        {"initial": [1.0], "history": [(1, -1, [0.0])], "actions": [0, 1]},
        {"initial": [0.0], "actions": []},
    ]


class LatentModel(unittest.TestCase):
    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None

    def test_observed_and_imagined_paths(self):
        for gated in (False, True):
            params = weights(gated)
            first, last, done = Latent.predict(roots(), weights=params)
            mix = 0.5 if gated else 1.0
            x = math.tanh(1.0) * mix
            y = x + mix * (math.tanh(x - 1.5) - x)
            self.assertAlmostEqual(first[0][0], x, places=6)
            self.assertAlmostEqual(last[1], y, places=6)
            self.assertAlmostEqual(first[2][0], 1 / (1 + math.exp(-2 * x)), places=6)
            self.assertAlmostEqual(last[2][0], 1 / (1 + math.exp(2 * y)), places=6)
            self.assertEqual(done, ([0.0], 0.0, []))
            model = Latent(roots(), weights=params, gamma=0.8, cuda=self.cuda)
            actual = model.search([0, 1, 2], budget=2, max_depth=1)
            self.assertEqual(actual.action, [1, 0, -1])
            self.assertEqual(actual.visits, [[1, 1], [1, 1], [0, 0]])
            for i, state in enumerate([x, y]):
                for a, sign in enumerate([-1, 1]):
                    q = 2 * sign * state + 0.4 * math.tanh(state - sign)
                    self.assertAlmostEqual(actual.qvalues[i][a][0], q, places=6)

    def test_recurrent_search_directly_teaches_a_root_distribution(self):
        for schedule in (
            ["thread", "warp"] if self.cuda is not None else ["tree", "grouped"]
        ):
            model = Latent(
                roots(), weights=weights(), gamma=0.8, cuda=self.cuda, schedule=schedule
            )
            settings = {"budget": 8, "max_depth": 2}
            full = model.search([0, 1], **settings)
            snapshot = model.search([0, 1], **settings, targets_for=0)
            forest = model.search([0, 1], **settings, retain_tree=True)
            self.assertEqual(forest.result(), full)
            self.assertEqual(
                forest.revalue().targets(use_visits=True).policy,
                snapshot.targets(use_visits=True).policy,
            )
            self.assertEqual(forest.revalue().values(), forest.revalue().values())
            self.assertEqual(snapshot.shape, (2, 2))
            mixed = snapshot.targets(temperature=0.5)
            for row, scores in enumerate(full.qvalues):
                z = [
                    math.exp(2 * q[0]) if n else 0
                    for q, n in zip(scores, full.visits[row], strict=True)
                ]
                expected = sum(w * q[0] for w, q in zip(z, scores, strict=True)) / sum(
                    z
                )
                self.assertAlmostEqual(mixed.value[row], expected)
                self.assertAlmostEqual(mixed.policy[row][0], z[0] / sum(z))
            with self.assertRaisesRegex(ValueError, r"root 1"):
                model.search([0, 2], **settings, targets_for=0)

    def test_reuse_budgets_and_root_masks(self):
        params = weights()
        model = Latent(roots(), weights=params, gamma=0, cuda=self.cuda)
        options = {
            "budget": 12,
            "row_budgets": [4, 7, 0],
            "search_single_action": True,
            "exclude": [[False, True], [False, False], [False, False]],
        }
        expected = Latent(roots(), weights=params, gamma=0, workers=2)
        report = model.search([0, 1, 0], **options)
        self.assertEqual(report.visits[0], [4, 0])
        self.assertEqual(sum(report.visits[1]), 7)
        self.assertEqual(sum(report.visits[2]), 0)
        self.assertEqual(report.visits, expected.search([0, 1, 0], **options).visits)
        self.assertEqual(report, model.search([0, 1, 0], **options))

    def test_tree_precision_follows_the_network(self):
        from ctypes import c_float

        args = {"weights": weights(), "gamma": 0.8, "cuda": self.cuda}
        with self.assertRaisesRegex(ValueError, "tree_precision"):
            LatentNetwork(**args, tree_precision="float")
        updates = [
            {"step": (1, -1.0, [0.0]), "actions": [0, 1]},
            {"initial": [1.0], "actions": [1, 0]},
            roots()[-1],
        ]
        for schedule in (
            ["thread", "warp"] if self.cuda is not None else ["tree", "grouped"]
        ):
            for precision in ("f32", "f32-compensated"):
                opts = dict(args, schedule=schedule, tree_precision=precision)
                network = LatentNetwork(**opts, projection_limit=1)
                before = network.prepare(roots())
                after = before.advance(updates)
                expected = Latent([roots()[1], roots()[0], roots()[2]], **opts)
                self.assertEqual(
                    after.predictions(),
                    Latent.predict(
                        [roots()[1], roots()[0], roots()[2]], weights=args["weights"]
                    ),
                )
                search = {"states": [0, 1, 2], "budget": 19, "row_budgets": [19, 2, 0]}
                report = after.search(**search)
                self.assertEqual(report, expected.search(**search))
                self.assertEqual(
                    report, after.search(retain_tree=True, **search).result()
                )
                self.assertEqual(
                    report.action, after.search(actions_only=True, **search)
                )
                for row in report.qvalues[:2]:
                    for (q,) in row:
                        self.assertEqual(q, c_float(q).value)

    def test_projection_limit(self):
        args = {"weights": weights(), "gamma": 0.8, "cuda": self.cuda}
        for bad, exception in [(True, TypeError), (3.5, TypeError), (-1, ValueError)]:
            with self.assertRaises(exception):
                Latent(roots(), projection_limit=bad, **args)
        reference = Latent(roots(), projection_limit=0, **args)
        options = {"budget": 53, "trace_decay": 0.625, "row_budgets": [35, 53, 1]}
        expected = reference.search([0, 1, 2], **options)
        for limit in (1, 8, 500):
            model = Latent(roots(), projection_limit=limit, **args)
            self.assertEqual(model.search([0, 1, 2], **options), expected)

    def test_cpu_schedules_preserve_all_results(self):
        h = 64
        size = (h + 5) * h + (h + 3) * h + (h + 1) * 7
        params = dict(
            weights(), hidden=h, data=[0.03 * math.sin(i) for i in range(size)]
        )
        answers = [
            Latent(
                roots(), weights=params, gamma=0.97, schedule=name, projection_limit=8
            ).search([0, 1, 2] * 5, budget=31)
            for name in ("tree", "grouped", "auto")
        ]
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(answers[0], answers[2])

    def test_varying_histories_keep_order_with_multiple_workers(self):
        params = weights(gated=True)
        rows = [
            {
                "initial": [i / 100],
                "history": [(j % 2, 0.25, [(i + j) / 100]) for j in range(i % 13)],
                "actions": [1, 0] if i % 7 else [],
            }
            for i in range(97)
        ]
        expected = [Latent.predict([row], weights=params)[0] for row in rows]
        for workers in (1, 3, 1000):
            predictions = Latent.predict(rows, weights=params, workers=workers)
            self.assertEqual(predictions, expected)
        roots = list(range(len(rows)))
        model = Latent(rows, weights=params, gamma=0.8, workers=1)
        parallel = Latent(rows, weights=params, gamma=0.8, workers=3)
        self.assertEqual(
            model.search(roots, budget=8), parallel.search(roots, budget=8)
        )
        self.assertEqual(Latent.predict([], weights=params, workers=3), [])
        with self.assertRaises(ValueError):
            Latent.predict(rows, weights=params, workers=0)
        with self.assertRaises(TypeError):
            Latent.predict(rows, weights=params, workers=True)
        rows[70]["history"][-1] = (0, float("nan"), [0.25])
        with self.assertRaises(ValueError):
            Latent.predict(rows, weights=params, workers=3)

    @unittest.skipUnless(find_spec("numpy"), "needs NumPy")
    def test_float32_parameter_buffers_are_snapshotted(self):
        import numpy as np

        class Custom(np.ndarray):
            def tolist(self):
                return weights(True)["data"]

        params = weights(True)
        data = np.array(params["data"], dtype=np.float32)
        expected = Latent.predict(roots(), weights=params)
        model = Latent(roots(), weights=params, gamma=0.5, cuda=self.cuda)
        settings = {"budget": 5, "max_depth": 2}
        result = model.search([0, 1, 2], **settings)
        # Non-contiguous, non-native, read-only, wider types, and custom tolist.
        readonly = data.copy()
        readonly.flags.writeable = False
        for values in (
            data.copy(),
            np.repeat(data, 2)[::2],
            data[::-1].copy()[::-1],
            data.astype(data.dtype.newbyteorder("S")),
            data.astype(np.float64),
            readonly,
            np.zeros_like(data).view(Custom),
        ):
            snapshot = dict(params, data=values)
            self.assertEqual(Latent.predict(roots(), weights=snapshot), expected)
            packed = Latent(roots(), weights=snapshot, gamma=0.5, cuda=self.cuda)
            if values.flags.writeable:
                values.fill(float("nan"))
            self.assertEqual(packed.search([0, 1, 2], **settings), result)
        for invalid in (
            data[:-1],
            np.full_like(data, np.inf),
            np.full_like(data, np.nan),
        ):
            with self.assertRaises(ValueError):
                Latent.predict(roots(), weights=dict(params, data=invalid))
        with self.assertRaises(TypeError):
            Latent.predict(roots(), weights=dict(params, data=data.reshape(1, -1)))

    def test_advance_tracks_full_histories_with_resets_and_mask_changes(self):
        params = weights(True)
        size = 69
        config = {"cuda": self.cuda, "workers": 1 if self.cuda is not None else 3}
        args = dict(config, weights=params, gamma=0.95, projection_limit=1)
        net = LatentNetwork(**args)
        rows = [
            {"initial": [i / 100], "history": [], "actions": [1, 0]}
            for i in range(size)
        ]
        start = batch = net.prepare(rows)
        indices = list(range(size))
        search = {"budget": 7, "max_depth": 3, "trace_decay": 0.7}
        original = batch.search(indices, **search)
        del net
        for t in range(5):
            updates = []
            for i, row in enumerate(rows):
                if not row["actions"] or (i + t) % 11 == 0:
                    reset = {"initial": [t / 5], "actions": [0, 1]}
                    updates.append(reset)
                    rows[i] = dict(reset, history=[])
                else:
                    step = (row["actions"][-1], t / 5, [i / 60])
                    row["history"].append(step)
                    row["actions"] = [[], [1, 0], [1], [0]][(i + t) % 4]
                    updates.append({"step": step, "actions": row["actions"]})
            batch = batch.advance(iter(updates))
            self.assertIsInstance(batch, LatentBatch)
            self.assertEqual(batch.predictions(), Latent.predict(rows, weights=params))
            expected = Latent(rows, **args).search(indices, **search)
            self.assertEqual(batch.search(indices, **search), expected)
        self.assertEqual(start.search(indices, **search), original)
        self.assertEqual(
            batch.search(indices, actions_only=True, **search), expected.action
        )
        self.assertEqual(
            batch.search(indices, retain_tree=True, **search).result(), expected
        )

    def test_failed_update_does_not_consume_prior_states(self):
        params = weights(True)
        batch = LatentNetwork(weights=params, gamma=0.8, cuda=self.cuda).prepare(
            roots()
        )
        before = batch.predictions()
        step = {"step": (0, 0.5, [1.0]), "actions": [1]}
        reset = {"initial": [0.2], "actions": [0]}
        good = [step, step, reset]
        advanced = batch.advance(good)
        params["data"].clear()
        for invalid in (
            good[:2],
            good + [step],
            [step] * 3,
            [step, dict(step, actions=[1, 1]), reset],
            [step, dict(step, initial=[1.0]), reset],
            [step, {"actions": [1]}, reset],
            [step, dict(reset, history=[]), reset],
            [step, dict(step, step=(0, 0, [float("nan")])), reset],
            [step, dict(step, step=(1, float("inf"), [1.0])), reset],
            [step, dict(step, step=(2, 1, [1.0])), reset],
        ):
            with self.assertRaises(ValueError):
                batch.advance(invalid)
        with self.assertRaisesRegex(ValueError, "lane 0"):
            advanced.advance(good)
        with self.assertRaises(TypeError):
            batch.advance([dict(step, step=(True, 1, [1.0])), step, reset])
        with self.assertRaises(TypeError):
            LatentBatch()
        self.assertEqual(batch.predictions(), before)
        self.assertEqual(batch.advance(good).predictions(), advanced.predictions())
        actual = advanced.search(
            [0, 1, 2], budget=2, search_single_action=True, targets_for=0
        )
        self.assertEqual(actual.targets().policy, [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])

    def test_schedule(self):
        for schedule in ("warp", "thread", "other"):
            with self.assertRaises(ValueError):
                Latent(roots(), gamma=1, weights=weights(), schedule=schedule)
        if self.cuda is not None:
            args = {"weights": weights(), "gamma": 0.8, "cuda": self.cuda}
            expected = Latent(roots(), **args).search([0, 1, 2], budget=9)
            for schedule in ("thread", "warp"):
                model = Latent(roots(), schedule=schedule, **args)
                actual = model.search([0, 1, 2], budget=9)
                self.assertEqual(expected.action, actual.action)
                self.assertEqual(expected.visits, actual.visits)
                for a, b in zip(expected.value, actual.value, strict=True):
                    self.assertAlmostEqual(a[0], b[0], places=10)

    def test_trace_returns(self):
        params = weights()
        model = Latent(roots(), weights=params, gamma=0.8, cuda=self.cuda)
        short = model.search([0, 1], budget=2, max_depth=1)
        traced = model.search([0, 1], budget=32, trace_decay=0.0)
        self.assertEqual(short.qvalues, traced.qvalues)
        self.assertEqual(
            model.search([0, 1], budget=9),
            model.search([0, 1], budget=9, trace_decay=1.0),
        )
        for decay in (-0.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                model.search([0], budget=7, trace_decay=decay)

    def test_inputs(self):
        root = roots()[0]
        for row in [
            dict(root, initial=[]),
            dict(root, initial=[math.inf]),
            dict(root, actions=[0, 0]),
            dict(root, actions=[2]),
            dict(root, history=[(2, 1, [0])]),
            dict(root, history=[(1, math.nan, [0])]),
        ]:
            with self.assertRaises(ValueError):
                Latent([row], gamma=1, weights=weights())
            with self.assertRaises(ValueError):
                Latent.predict([row], weights=weights())
        with self.assertRaises(ValueError):
            Latent(roots(), gamma=1, weights=dict(weights(), data=[]))
        with self.assertRaises(ValueError):
            Latent(roots(), gamma=math.nan, weights=weights())
        with self.assertRaises(TypeError):
            Latent.predict([dict(root, actions=[True])], weights=weights())
