"""One set of action values can teach several policies without repeating search."""

import math
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from arbolearn_native import (
    RootBatch,
    cuda_count,
    release_root_staging,
    release_workers,
    root_targets,
    root_values,
)

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


class Targets(unittest.TestCase):
    def test_argmax_preserves_slot_order_across_warps_and_masks(self):
        gpu = 0 if TEST_CUDA else None
        scores = [4.0 if i in (0, 31, 32, 65) else -2.0 for i in range(67)]
        mask = [[i >= lower for i in range(67)] for lower in (1, 32, 33)]
        rows = [scores] * 3
        batch = RootBatch(rows, eligible=mask, cuda=gpu)
        result = batch.targets(argmax=True)
        self.assertEqual(
            result.policy,
            [[float(i == winner) for i in range(67)] for winner in (31, 32, 65)],
        )
        self.assertEqual(batch.values(argmax=True), [4.0] * 3)
        self.assertEqual(
            result, root_targets(rows, eligible=mask, cuda=gpu, argmax=True)
        )
        self.assertEqual(batch.targets().policy[1][32], 0.5)
        self.assertEqual(batch.prepare(argmax=True).shape, batch.shape)
        for invalid in (
            {"epsilon": 0.0},
            {"elite": 1},
            {"temperature": 1.0},
            {"use_visits": True},
        ):
            with self.assertRaises(ValueError):
                batch.values(argmax=True, **invalid)
        with self.assertRaises(TypeError):
            batch.targets(argmax=1)

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    def test_repeated_large_uploads_preserve_concurrent_snapshots(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        shape = (513, 256)
        mask = np.full(shape, 255, dtype=np.uint8).view(bool)
        mask[:, 0] = False

        def snapshot(x):
            q = np.full(shape, x, dtype=np.float64)
            q[:, 0] = -np.inf
            critic = q.copy()
            critic[:, 2] = x + 10.0
            counts = np.zeros(shape, dtype=np.uint32)
            counts[:, 0] = 1
            counts[:, 2] = 2
            batch = RootBatch(q, critic=critic, eligible=mask, counts=counts, cuda=0)
            q.fill(999.0)
            critic.fill(-1.0)
            counts.fill(0)
            return batch

        with ThreadPoolExecutor(max_workers=2) as pool:
            batches = list(pool.map(snapshot, range(4)))
        idle = release_root_staging()
        self.assertGreaterEqual(idle, 0)
        self.assertLessEqual(idle, 64 * 1024 * 1024)
        self.assertEqual(release_root_staging(), 0)
        for i, batch in enumerate(batches):
            np.testing.assert_array_equal(
                batch.values(argmax=True, arrays=True), float(i)
            )
            np.testing.assert_array_equal(
                batch.values(use_visits=True, arrays=True), float(i + 10)
            )
        bad = np.ones(shape, dtype=np.float64)
        bad[-1, -1] = np.nan
        with self.assertRaises(ValueError):
            RootBatch(bad, eligible=mask, cuda=0)
        with self.assertRaises(ValueError):
            RootBatch(np.ones_like(bad), critic=bad, eligible=mask, cuda=0)
        np.testing.assert_array_equal(snapshot(3).values(argmax=True, arrays=True), 3.0)

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    def test_large_snapshots_preserve_tail_rows_and_global_failures(self):
        import numpy as np

        # Non-aligned blocks, a partial final block, and masked padding.
        shape = 2053, 513
        scores = np.zeros(shape)
        scores[:, 0] = np.nan
        scores[:, -1] = 3.0
        mask = np.ones(shape, dtype=bool)
        mask[:, 0] = False
        counts = np.zeros(shape, dtype=np.uint32)
        counts[:, 1] = 1
        critic = np.zeros_like(scores)
        ordered = np.arange(shape[0], dtype=np.float64)
        critic[:, 1] = ordered
        critic[:, -1] = -ordered
        batch = RootBatch(scores, critic=critic, eligible=mask, counts=counts, cuda=0)
        for options in [
            {"argmax": True},
            {"epsilon": 0.25},
            {"elite": 3},
            {"temperature": 0.9},
            {},
            {"visits": counts},
        ]:
            actual = root_values(
                scores, critic=critic, eligible=mask, arrays=True, cuda=0, **options
            )
            ready = {"use_visits": True} if "visits" in options else options
            np.testing.assert_array_equal(actual, batch.values(arrays=True, **ready))
            self.assertFalse(actual.flags.writeable)
        # Slot 512 is the first CUDA lane. The prior slot wins a tie.
        scores[:, 1] = 3.0
        picked = root_values(scores, critic=critic, eligible=mask, argmax=True, cuda=0)
        np.testing.assert_array_equal(picked, ordered)
        scores[:, 1] = 0.0
        for rule in [{"argmax": True}, {"epsilon": 0.0}, {"elite": 1}]:
            np.testing.assert_array_equal(
                root_values(scores, eligible=mask, arrays=True, cuda=0, **rule), 3.0
            )
        counts[-1, 1] = 0
        with self.assertRaisesRegex(ValueError, "root 2052"):
            root_values(scores, critic=critic, visits=counts, eligible=mask, cuda=0)
        critic[-1, -1] = np.inf
        with self.assertRaisesRegex(ValueError, "row 2052"):
            root_values(scores, critic=critic, eligible=mask, cuda=0)
        with self.assertRaisesRegex(ValueError, "row 2052"):
            root_values(critic, eligible=mask, cuda=0)
        mask[-2] = False
        with self.assertRaisesRegex(ValueError, "root 2051"):
            root_values(critic, eligible=mask, cuda=0)
        with self.assertRaisesRegex(ValueError, "root 2051"):
            RootBatch(scores, critic=critic, eligible=mask, cuda=0)
        scores.fill(0)
        critic.fill(9)
        counts.fill(1)
        self.assertLessEqual(release_root_staging(), 64 * 1024 * 1024)
        np.testing.assert_array_equal(batch.values(argmax=True, arrays=True), -ordered)
        np.testing.assert_array_equal(
            batch.values(use_visits=True, arrays=True), ordered
        )
        np.testing.assert_array_equal(
            root_values(critic, argmax=True, arrays=True, cuda=0), 9.0
        )

    def test_releasing_staging_is_safe_on_cpu(self):
        batch = RootBatch([[1, 2]])
        release_root_staging()
        self.assertEqual(release_root_staging(), 0)
        self.assertEqual(batch.values(), [2.0])

    def test_pool_reuses_independent_jobs_across_threads_and_worker_limits(self):
        batch = RootBatch([[1, 2, 3, 4] * 16] * 1025)

        def repeated(workers):
            try:
                for count in (workers, 1, 4, 2):
                    self.assertEqual(batch.values(workers=count), [4.0] * 1025)
                release_workers()
                self.assertEqual(
                    batch.values(workers=workers, epsilon=1.0), [2.5] * 1025
                )
            finally:
                release_workers()

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(repeated, [2, 4, 1]))

    def test_masks_over_nonzero_bytes_obey_numpy_boolean_semantics(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        gpu = 0 if TEST_CUDA else None
        raw = np.array([[0, 2, 255]], dtype=np.uint8)
        batch = RootBatch([[19, 1, 3]], eligible=raw.view(np.bool_), cuda=gpu)
        raw.fill(0)
        self.assertEqual(batch.targets(epsilon=1).policy, [[0, 0.5, 0.5]])

    def test_traces_share_roots_across_successors_and_survive_a_second_rule(self):
        gpu = 0 if TEST_CUDA else None
        batch = RootBatch([[2, 6], [3, 1]], counts=[[1, 1], [1, 3]], cuda=gpu)
        # Only lane one truncates at the first step. Its next reset must leave the earlier bootstrap intact.
        args = ([[1, 2], [4, 44], [5, 6]], [[1, 1], [0, 1], [0, 1]], [[1, -1], [-1, 0]])
        ids = [[0, 1], [99, 1], [99, 0]]
        tree = batch.traces(*args, successors=ids, use_visits=True)
        correction = batch.traces(
            *args, successors=ids, behavior=[[0.25, 0], [0, 0.5]], use_visits=True
        )
        batch.targets(temperature=1)
        del batch
        self.assertEqual(tree.shape, (3, 2))
        self.assertEqual(tree.run(), [[4, 3.5], [4, 47.25], [5, 10]])
        self.assertEqual(correction.run(), [[3, 3.5], [4, 49], [5, 10]])
        self.assertEqual(tree.run(gamma=0), args[0])
        self.assertEqual(tree.run(trace_decay=0), [[5, 3.5], [4, 45.5], [5, 10]])

    def test_traces_require_valid_live_indices_and_probabilities(self):
        gpu = 0 if TEST_CUDA else None
        batch = RootBatch(
            [[1, 2], [0, 3]], eligible=[[True, False], [True, True]], cuda=gpu
        )
        data = {"rewards": [[0], [9]], "discounts": [[1], [0]], "next_actions": [[0]]}
        for patch in [
            {"successors": [[1]]},
            {"successors": [[2], [0]]},
            {"successors": [[2**32], [0]]},
            {"behavior": [[0.0]]},
            {"next_actions": [[1]]},
            {"next_actions": [[-2]]},
            {"next_actions": [[False]]},
            {"next_actions": [[2**31]]},
            {"next_actions": None},
            {"epsilon": 0.1, "temperature": 2.0},
        ]:
            with self.subTest(patch=patch), self.assertRaises((TypeError, ValueError)):
                batch.traces(**(data | patch))
        self.assertEqual(batch.traces(**data).run(), [[9], [9]])
        self.assertEqual(batch.traces([[2, 3]], [[1, 0]], []).run(), [[3, 3]])

    def test_trace_arrays_accept_strides_and_byte_order(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        gpu = 0 if TEST_CUDA else None
        batch = RootBatch([[2.0, 6.0]], cuda=gpu)
        slots = np.array([[1, 0]], dtype=">i8")[:, ::-1]
        rows = np.zeros((2, 2), dtype=">u4")
        result = batch.traces(
            [[0, 0], [4, 4]], [[1, 1], [0, 0]], slots, successors=rows, epsilon=1
        )
        values = result.run(arrays=True)
        self.assertFalse(values.flags.writeable)
        np.testing.assert_array_equal(values, [[5.0, 3.0], [4.0, 4.0]])
        with self.assertRaises(ValueError):
            batch.traces(
                [[0, 0], [4, 4]],
                [[1, 1], [0, 0]],
                np.full((1, 2), 2**32 - 1, dtype=np.uint32),
                successors=rows,
            )

    def test_single_read_keeps_pair_validation_and_uses_only_visited_critic_slots(self):
        gpu = 0 if TEST_CUDA else None
        scores = [[9.0, -4.0, math.nan], [math.inf, 1.0, 3.0]]
        critic = [[7.0, 1.0, math.inf], [math.nan, -2.0, -3.0]]
        counts = [[1, 2, 3], [2**32 - 1, 1, 0]]
        mask = [[True, True, False], [False, True, True]]
        options = {"critic": critic, "visits": counts, "eligible": mask, "cuda": gpu}
        pair = RootBatch(scores, critic=critic, counts=counts, eligible=mask, cuda=gpu)
        expected = pair.targets(use_visits=True)
        self.assertEqual(root_targets(scores, **options), expected)
        self.assertEqual(root_values(scores, **options), expected.value)
        self.assertEqual(pair.values(argmax=True), [7.0, -3.0])
        self.assertEqual(
            root_values(scores, critic=critic, eligible=mask, argmax=True, cuda=gpu),
            [7.0, -3.0],
        )
        self.assertEqual(
            root_values([[2, 3]], visits=[[0, 1]], critic=[[4, 5]], cuda=gpu), [5.0]
        )
        for run in (root_targets, root_values):
            for key, invalid in (
                ("eligible", [[False] * 3] * 2),
                ("critic", [[1, 2]]),
                ("visits", [[0] * 3] * 2),
                ("epsilon", 0.0),
            ):
                with self.assertRaises(ValueError):
                    run(scores, **(options | {key: invalid}))
            for invalid in (
                [[math.nan, 2, 3], [0, 1, 2]],
                [[1, 2, 3], [4, 5, -math.inf]],
            ):
                with self.assertRaises(ValueError):
                    run(invalid, **options)
            with self.assertRaises(ValueError):
                run([[float("inf")]], visits=[[1]], critic=[[0]], cuda=gpu)
            with self.assertRaises(ValueError):
                run([[1.0]], visits=[[1]], critic=[[math.nan]], cuda=gpu)
        self.assertEqual(
            root_values([[1, 3, 3]], temperature=0.5),
            root_targets([[1, 3, 3]], temperature=0.5).value,
        )

    def test_visits_and_masks_keep_padded_slots_in_place(self):
        q = [[5, 1, 3], [float("nan"), -2, 3]]
        mask = [[True, True, False], [False, True, True]]
        out = root_targets(q, eligible=mask, visits=[[3, 1, 4], [9, 1, 0]])
        self.assertEqual(out.policy, [[0.75, 0.25, 0], [0, 1, 0]])
        self.assertEqual(out.value, [4, -2])
        self.assertEqual(root_targets(q, eligible=mask).value, [5, 3])

    def test_uniform_ties_partial_elite_and_softmax(self):
        q = [[1, 5, 3, 3], [2, 2, 2, 2]]
        elite = root_targets(q, elite=2)
        self.assertEqual(elite.policy[0], [0, 0.5, 0.25, 0.25])
        self.assertEqual(elite.value, [4, 2])
        self.assertEqual(elite.policy[1], [0.25] * 4)
        self.assertEqual(root_targets(q), root_targets(q, elite=1))
        greedy = root_targets(q, epsilon=0.5)
        self.assertEqual(greedy.policy[0], [0.125, 0.625, 0.125, 0.125])
        self.assertEqual(greedy.value[0], 4)
        soft = root_targets([[1e308, -1e308]], temperature=1e308)
        self.assertAlmostEqual(soft.policy[0][0], 1 / (1 + math.exp(-2)))
        self.assertTrue(math.isfinite(soft.value[0]))

    def test_visits_require_unsigned_counts_and_a_positive_total(self):
        for counts in ([1.0], [-1], [2**32], [0], [True], [2, 3]):
            with (
                self.subTest(counts=counts),
                self.assertRaises((ValueError, TypeError)),
            ):
                root_targets([[1]], visits=[counts])
        self.assertEqual(root_targets([[1]], visits=[[2**32 - 1]]).value, [1])

    def test_malformed_inputs_do_not_allow_implicit_rule_changes(self):
        for q in ([], [[]], [1], [[1], [1, 2]], [[float("inf")]]):
            with self.subTest(q=q), self.assertRaises(ValueError):
                root_targets(q)
        for opts in (
            {"eligible": [[False]]},
            {"eligible": [[1]]},
            {"eligible": []},
            {"epsilon": 1.1},
            {"epsilon": 0, "elite": 1},
            {"temperature": 0.0},
            {"temperature": math.nan},
            {"elite": 0},
            {"elite": 2**65},
            {"elite": True},
            {"elite": 1.0},
            {"workers": False},
            {"workers": 0},
        ):
            with self.subTest(opts=opts), self.assertRaises((ValueError, TypeError)):
                root_targets([[1]], **opts)

    def test_prepared_inputs_keep_counts_and_scores_independent(self):
        scores = [[1, 3], [8, 2]]
        counts = [[4, 0], [3, 1]]
        eligible = [[True, True], [True, True]]
        batch = RootBatch(scores, counts=counts, eligible=eligible)
        self.assertEqual(batch.shape, (2, 2))
        scores[0][0] = 5
        counts[0][0] = 0
        eligible[1][0] = False
        self.assertEqual(batch.targets().value, [3, 8])
        self.assertEqual(batch.targets(use_visits=True, workers=2).value, [1, 6.5])
        self.assertEqual(batch.targets(elite=2).value, [2, 5])
        with self.assertRaises(ValueError):
            RootBatch(scores).targets(use_visits=True)
        with self.assertRaises(TypeError):
            batch.targets(use_visits=1)

    def test_values_only_reuse_and_rule_changes(self):
        gpu = 0 if TEST_CUDA else None
        q = [[1, 5, 3, 3], [2, 2, 2, 2], [5, math.nan, -1, 5]]
        mask = [[True] * 4, [True] * 4, [True, False, True, True]]
        ns = [[1, 2, 3, 4]] * 3
        batch = RootBatch(q, eligible=mask, counts=ns, cuda=gpu)
        cpu = RootBatch(q, eligible=mask, counts=ns)
        opts = [
            {"elite": 2},
            {"use_visits": True},
            {"temperature": 0.5},
            {"epsilon": 0.3},
            {},
        ]
        for config in opts:
            predicted = batch.values(**config)
            actual = batch.targets(**config)
            self.assertEqual(predicted, actual.value)
            expected = cpu.targets(**config)
            for a, b in zip(actual.policy, expected.policy, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertAlmostEqual(x, y, places=12)
            for x, y in zip(predicted, expected.value, strict=True):
                self.assertAlmostEqual(x, y, places=12)
        with self.assertRaises(ValueError):
            batch.values(elite=4)
        if gpu is not None:
            with self.assertRaises(ValueError):
                batch.values(workers=2)
        # The same resident buffers can serve concurrent callers under different rules.
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda opt: batch.values(**opt), opts * 2))
        self.assertEqual(results, [batch.targets(**opt).value for opt in opts] * 2)
        self.assertEqual(root_targets(q, eligible=mask, cuda=gpu).value, [5, 2, 5])

    def test_bad_backend_fails_before_use(self):
        for index in (-1, False, 0.1, cuda_count()):
            with self.assertRaises((TypeError, ValueError)):
                RootBatch([[1]], cuda=index)

    def test_array_views_retain_their_results_after_reuse_and_drop(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        gpu = 0 if TEST_CUDA else None
        q = np.arange(63 * 257, dtype=np.float64).reshape(63, 257)
        batch = RootBatch(q, cuda=gpu)
        policy, values = batch.targets(arrays=True)
        prior = batch.values(epsilon=1, arrays=True)
        for _ in range(4):
            changed = batch.targets(temperature=2, arrays=True)
            self.assertLess(changed.policy[0, -1], 1)
        del batch
        np.testing.assert_array_equal(values, q[:, -1])
        np.testing.assert_allclose(prior, q.mean(axis=1))
        np.testing.assert_array_equal(policy[:, :-1], 0)
        np.testing.assert_array_equal(policy[:, -1], 1)
        for a in (policy, values, prior):
            self.assertTrue(memoryview(a).readonly)
            with self.assertRaises(ValueError):
                a.setflags(write=True)

    def test_unaligned_tables_and_counts_are_copied_before_detaching(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        raw = bytearray(64)
        scores = np.ndarray((1, 3), np.float64, buffer=raw, offset=1)
        counts = np.ndarray((1, 3), np.uint32, buffer=raw, offset=33)
        self.assertFalse(scores.flags.aligned or counts.flags.aligned)
        scores[:] = [0.0, 3.0, 9.0]
        counts[:] = [1, 0, 3]
        cuda = 0 if TEST_CUDA else None
        batch = RootBatch(scores, counts=counts, cuda=cuda)
        scores[:] = np.nan
        counts[:] = 0
        self.assertEqual(batch.values(use_visits=True), [6.75])
        self.assertEqual(batch.targets().policy, [[0, 0, 1]])

    def test_strided_arrays_and_non_native_byte_order(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        q = np.array([[1, 5], [2, 3]], dtype=">f4")[:, ::-1]
        counts = np.array([[1, 3], [4, 5]], dtype=">u4")[:, ::-1]
        eligible = np.array([[True, True], [False, True]])[:, ::-1]
        result = root_targets(
            q, eligible=eligible, visits=counts, arrays=True, workers=4
        )
        np.testing.assert_array_equal(result.policy, [[0.75, 0.25], [1.0, 0.0]])
        np.testing.assert_array_equal(result.value, [4.0, 3.0])
        gpu = 0 if TEST_CUDA else None
        values = RootBatch(q, eligible=eligible, counts=counts, cuda=gpu).values(
            use_visits=True, arrays=True
        )
        np.testing.assert_allclose(values, result.value, rtol=2e-12)
        for column in (*result, values):
            self.assertEqual(column.dtype, np.float64)
            self.assertFalse(column.flags.writeable)
        for invalid in (
            counts.astype(float),
            -counts.astype(int),
            counts.astype(np.uint64) << 32,
        ):
            with self.assertRaises((TypeError, ValueError)):
                root_targets(q, visits=invalid)
        with self.assertRaises(TypeError):
            root_targets(q, eligible=counts)
        with self.assertRaises(ValueError):
            root_targets(q, eligible=eligible[:, 0])
