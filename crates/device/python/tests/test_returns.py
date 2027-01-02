"""Native targets from lists or arrays. The list cases need only Python."""

import os
import unittest
from array import array

from arbolearn_native import AdvantageBatch, TraceBatch, cuda_count, off_policy_returns

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


class Returns(unittest.TestCase):
    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None
        self.inputs = [
            [[1, 2], [3, 4], [5, 6]],
            [[1, 1], [0, 1], [0.5, 1]],
            [[1, 2], [0, 4], [5, 6]],
            [[2, 0], [0, 1]],
            [[0.5, 0], [0, 0.75]],
        ]

    def test_tree_and_retrace_with_windows_and_terminal(self):
        tree = TraceBatch(*self.inputs, cuda=self.cuda)
        ratios = TraceBatch(
            *self.inputs, behavior=[[0.25, 1], [0, 0.75]], cuda=self.cuda
        )
        self.inputs[0][0][0] = 999
        self.assertEqual(tree.shape, (3, 2))
        self.assertEqual(tree.run(), [[2.5, 4], [3, 16.25], [7.5, 12]])
        self.assertEqual(ratios.run(), [[3, 4], [3, 19], [7.5, 12]])
        self.assertEqual(tree.run(gamma=0), [[1, 2], [3, 4], [5, 6]])
        self.assertEqual(ratios.run(trace_decay=0), [[2, 4], [3, 8], [7.5, 12]])
        self.assertEqual(
            TraceBatch([[7]], [[0.5]], [[2]], [], [], cuda=self.cuda).run(), [[8]]
        )

    def test_compensation_is_per_call_for_all_frozen_layouts(self):
        m = 2.0**54
        r = [[-m], [m], [1.0]]
        d = [[1.0], [1.0], [0.0]]
        v = [[0.0]] * 3
        for batch in (
            TraceBatch.from_edges(r, d, cuda=self.cuda),
            TraceBatch(r, d, v, v[:-1], d[:-1], cuda=self.cuda),
            TraceBatch.vtrace(r, d, v, v, cuda=self.cuda),
            AdvantageBatch(r, d, v, v, cuda=self.cuda),
        ):
            with self.subTest(batch=type(batch)):
                self.assertEqual(batch.run(), [[0.0], [m], [1.0]])
                self.assertEqual(batch.run(compensated=True), [[1.0], [m], [1.0]])
                self.assertEqual(batch.run(trace_decay=0.0, compensated=True), r)
                with self.assertRaises(TypeError):
                    batch.run(compensated=1)
                with self.assertRaises(ValueError):
                    batch.run(compensated=True, trace_decay=-1.0)
                self.assertEqual(batch.run(), [[0.0], [m], [1.0]])

    def test_long_lanes_keep_exact_returns_with_staggered_cuts(self):
        steps = 533
        rewards = [[1, -2, 3]] * steps
        discounts = [[int(t % 37 != 0), 1, 1] for t in range(steps)]
        values = [[0, 0, 0]] * steps
        q = values[:-1]
        weights = [[1, int(t % 17 != 7), int(t % 101 != 11)] for t in range(steps - 1)]
        batch = TraceBatch(rewards, discounts, values, q, weights, cuda=self.cuda)
        expected = [None] * steps
        later = [0, 0, 0]
        for t in reversed(range(steps)):
            c = weights[t] if t + 1 < steps else [0, 0, 0]
            later = [
                r + d * p * v for r, d, p, v in zip(rewards[t], discounts[t], c, later)
            ]
            expected[t] = later
        self.assertEqual(batch.run(), expected)
        self.assertEqual(batch.run(compensated=True), expected)
        self.assertEqual(batch.run(trace_decay=0), rewards)
        self.assertEqual(batch.run(), expected)

    def test_readonly_views_accept_strided_inputs(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        matrices = [np.asarray(v, dtype=">f4")[:, ::-1] for v in self.inputs]
        batch = TraceBatch(*matrices, cuda=self.cuda)
        result = batch.run(arrays=True)
        self.assertEqual(result.dtype, np.float64)
        self.assertFalse(result.flags.writeable)
        direct = off_policy_returns(*matrices, arrays=True, cuda=self.cuda)
        self.assertFalse(direct.flags.writeable)
        np.testing.assert_array_equal(direct, result)
        batch.run(gamma=0)
        np.testing.assert_array_equal(result, [[4, 2.5], [16.25, 3], [12, 7.5]])
        matrices[-1] = np.ones((3, 2))
        with self.assertRaises(ValueError):
            TraceBatch(*matrices)

    def test_read_only_views_own_their_transfers(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        batch = TraceBatch(*self.inputs, cuda=self.cuda)
        first = batch.run(gamma=0.5, arrays=True)
        last = batch.run(gamma=0.0, arrays=True)
        del batch
        np.testing.assert_array_equal(last, self.inputs[0])
        np.testing.assert_allclose(first, TraceBatch(*self.inputs).run(gamma=0.5))
        with self.assertRaises(ValueError):
            first.setflags(write=True)

    def test_dimensions_probabilities_and_backend(self):
        with self.assertRaises(ValueError):
            TraceBatch(*self.inputs, cuda=cuda_count())
        with self.assertRaises(TypeError):
            TraceBatch(*self.inputs, cuda=True)
        with self.assertRaises(ValueError):
            TraceBatch(*self.inputs, behavior=[[0, 1], [1, 1]])
        with self.assertRaises(ValueError):
            TraceBatch(*self.inputs, behavior=[])
        with self.assertRaises(ValueError):
            TraceBatch(*self.inputs).run(trace_decay=float("nan"))
        with self.assertRaises(ValueError):
            TraceBatch([], [], [], [], [])
        self.inputs[4][1][1] = 2
        with self.assertRaises(ValueError):
            TraceBatch(*self.inputs)
        self.inputs[4][1].pop()
        with self.assertRaises(ValueError):
            TraceBatch(*self.inputs)

    def test_one_pass_matches_a_frozen_batch(self):
        for behavior in (None, [[0.25, 1], [0, 0.75]]):
            frozen = TraceBatch(*self.inputs, behavior=behavior, cuda=self.cuda)
            for gamma, trace in ((1, 1), (0.9, 0.35), (0, 1), (1, 0)):
                expected = frozen.run(gamma=gamma, trace_decay=trace)
                actual = off_policy_returns(
                    *self.inputs,
                    behavior=behavior,
                    gamma=gamma,
                    trace_decay=trace,
                    cuda=self.cuda,
                )
                self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            off_policy_returns(*self.inputs, behavior=[[0, 1], [1, 1]])
        with self.assertRaises(ValueError):
            off_policy_returns(*self.inputs, gamma=float("nan"))

    def test_internal_buffers_reject_short_or_extra_columns(self):
        from arbolearn_native._native import NativeTraces

        one = array("d", [1])
        empty = memoryview(one)[:0]
        columns = [one, one, one, empty, empty]
        self.assertEqual(
            len(memoryview(NativeTraces.scan(1, columns, 1, 1)).tobytes()), 8
        )
        for bad in (columns[:-1], columns + [empty, empty], [one * 2] + columns[1:]):
            with self.assertRaises(ValueError):
                NativeTraces.scan(1, bad, 1, 1)
            with self.assertRaises(ValueError):
                NativeTraces(1, bad, None)

    def test_mutable_inputs_are_snapshots_and_zero_step_actions_need_no_bytes(self):
        from arbolearn_native._native import NativeTraces

        one = array("d", [1])
        empty = memoryview(one)[:0]
        columns = [one, one, one, empty, empty]
        frozen = NativeTraces(1, columns, self.cuda)
        one[0] = 0
        actual = frozen.run(1, 1)
        self.assertEqual(array("d", memoryview(actual).tobytes()).tolist(), [2.0])
        self.assertEqual(off_policy_returns([[1]], [[1]], [[1]], [], []), [[2.0]])

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    def test_large_uploads_own_all_inputs_before_the_first_read(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")

        from concurrent.futures import ThreadPoolExecutor

        def compare(snapshot, reference):
            for gamma, precise in ((0.0, False), (0.875, False), (0.875, True)):
                args = {
                    "gamma": gamma,
                    "trace_decay": 0.75,
                    "arrays": True,
                    "compensated": precise,
                }
                actual = snapshot.run(**args)
                expected = reference.run(**args)
                # Zero continuation isolates the uploaded inputs. The
                # compensated scans also agree exactly on these columns.
                # Ordinary CUDA prefixes reassociate a long CPU recurrence.
                if precise or gamma == 0.0:
                    np.testing.assert_array_equal(
                        actual.view("u8"), expected.view("u8")
                    )
                else:
                    np.testing.assert_array_max_ulp(actual, expected, maxulp=1)

        # The first 32 values qualify for the smallest transport. A late
        # word can force either of the wider formats. Keep the first
        # snapshots alive while a later one requests the same storage.
        pairs = []
        for last in [0.5, float(np.float32(0.5001)), 1.0 / 3.0]:
            r = np.full((1025, 64), 0.5)
            r[-1, -1] = last
            d = np.full_like(r, 0.5)
            v = np.full_like(r, 1.0)
            q = np.full_like(r[:-1], -0.25)
            p = np.full_like(q, 0.25)
            mu = np.full_like(q, 0.5)
            args = (r, d, v, q, p)
            reference = TraceBatch(*args, behavior=mu)
            snapshot = TraceBatch(*args, behavior=mu, cuda=0)
            for src in (*args, mu):
                src.fill(np.nan)
            pairs.append((snapshot, reference))
        # The first scan on a fresh thread must wait for any queued
        # expansion kernel, even if its producer has already moved on.
        with ThreadPoolExecutor(max_workers=2) as readers:
            results = [readers.submit(compare, *pair) for pair in reversed(pairs)]
            for result in results:
                result.result()

        # A block boundary splits the final row after 44 of 100 lanes.
        r = np.full((2622, 100), 0.125)
        d = np.full_like(r, 0.5)
        v = np.full_like(r, 0.25)
        child = np.full_like(r, 0.75)
        cuts = np.zeros_like(r, dtype=bool)
        cuts[7::17] = True
        reference = TraceBatch.vtrace(r, d, v, child, cuts=cuts)
        snapshot = TraceBatch.vtrace(r, d, v, child, cuts=cuts, cuda=0)
        for src in (r, d, v, child):
            src.fill(np.nan)
        cuts[:] = True
        with ThreadPoolExecutor(max_workers=1) as reader:
            reader.submit(compare, snapshot, reference).result()

    def test_retained_views_are_never_reused_by_a_later_cpu_scan(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        from arbolearn_native import vtrace

        r = np.arange(65536, dtype=np.float64).reshape(-1, 8)
        z = np.zeros_like(r)
        one = np.ones_like(r)
        batch = TraceBatch(r, z, z, z[:-1], one[:-1])
        frozen = batch.run(gamma=1.0, trace_decay=1.0, arrays=True)
        view = vtrace(r, z, z, z, arrays=True)[1:, 2:7]
        self.assertFalse(frozen.flags.writeable)
        self.assertFalse(view.flags.writeable)
        for i in range(6):
            size = 512 if i % 2 else len(r)
            current = r[:size] + i + 1.0
            zeros = z[:size]
            np.testing.assert_array_equal(
                vtrace(
                    current, zeros, zeros, zeros, arrays=True, advantages=bool(i % 2)
                ),
                current,
            )
            np.testing.assert_array_equal(
                off_policy_returns(
                    -current, zeros, zeros, zeros[:-1], one[: size - 1], arrays=True
                ),
                -current,
            )
        broken = one.copy()
        broken[-1, -1] = -0.5
        with self.assertRaises(ValueError):
            vtrace(r, broken, z, z, arrays=True)
        np.testing.assert_array_equal(frozen, r)
        np.testing.assert_array_equal(view, r[1:, 2:7])
        np.testing.assert_array_equal(vtrace(z, z, z, z, arrays=True), z)
