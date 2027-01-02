"""One extra prediction row supplies the bootstrap for every lane."""

import os
import unittest

from arbolearn_native import AdvantageBatch, TraceBatch, gae, vtrace

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

try:
    import numpy as np
except ImportError:
    np = None

DEVICES = (None, 0) if TEST_CUDA else (None,)


class TestValuePath(unittest.TestCase):
    def test_terminal_and_explicit_bootstrap(self):
        r = [[1, 2], [4, 5]]
        d = [[1, 0], [0, 1]]
        path = [[3, 2], [6, 7], [float("nan"), -8]]
        for device in DEVICES:
            self.assertEqual(
                gae(r, d, path, cuda=device, gamma=0.5), [[0, 0], [-2, -6]]
            )
            self.assertEqual(
                vtrace(r, d, path, cuda=device, gamma=0.5), [[3, 2], [4, 1]]
            )
            opts = {
                "target": [[0.25] * 2] * 2,
                "behavior": [[0.5] * 2] * 2,
                "cuts": [[True, False], [False, False]],
                "cuda": device,
            }
            frozen = TraceBatch.vtrace(r, d, path, **opts)
            centered = AdvantageBatch(r, d, path, gamma=0.5, **opts)
            path[0][0] += 100
            self.assertEqual(frozen.run(gamma=0.5), [[3.5, 2], [5, 4]])
            self.assertEqual(centered.run(), [[0.5, 0], [-1, -3]])
            path[0][0] -= 100

    def test_reject_bad_path_and_explicit_successor_lengths(self):
        r = [[0.0, 0.0]]
        for fn in (vtrace, gae, TraceBatch.vtrace, AdvantageBatch):
            for values in (r, r * 3, [[0.0]] * 2):
                with self.assertRaises(ValueError):
                    fn(r, r, values)
            with self.assertRaises(ValueError):
                fn(r, r, r * 2, r)

    @unittest.skipIf(np is None, "NumPy required for strided arrays")
    def test_parallel_snapshot_matches_separate_columns(self):
        shape = (513, 64)
        rng = np.random.default_rng(17)
        r, d, p, mu = rng.random((4, *shape))
        path = rng.standard_normal((514, 64))[:, ::-1]
        for options in ({}, {"target": p, "behavior": mu}):
            for centered in (False, True):
                args = {
                    "advantages": centered,
                    "arrays": True,
                    "gamma": 0.97,
                    "trace_decay": 0.85,
                    **options,
                }
                expected = vtrace(r, d, path[:-1], path[1:], **args)
                for workers in (1, 3):
                    np.testing.assert_array_equal(
                        vtrace(r, d, path, workers=workers, **args), expected
                    )
