"""An invalid batch reports the same row regardless of the output or block size."""

import os
import unittest

from arbolearn_native import root_targets, root_values

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


class RootErrors(unittest.TestCase):
    def test_first_conflict(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")

        devices = [None, 0] if TEST_CUDA else [None]
        # Cover the small snapshot, a single upload and a multi-block read.
        for rows in (3, 512, 2051):
            shape = (rows, 512)
            scores = np.zeros(shape)
            critic = scores.copy()
            critic[-1, 1] = np.nan
            conflict = critic.copy()
            conflict[1, 0] = np.inf
            counts = np.ones(shape, dtype=np.uint32)
            counts[1] = 0
            mask = np.ones(shape, dtype=bool)
            mask[1, 1:] = False
            for cuda in devices:
                for read in root_targets, root_values:
                    with self.subTest(rows=rows, cuda=cuda, read=read.__name__):
                        with self.assertRaisesRegex(ValueError, "root 1$"):
                            read(scores, visits=counts, critic=critic, cuda=cuda)
                        with self.assertRaisesRegex(ValueError, "invalid search"):
                            read(
                                scores, elite=2, eligible=mask, critic=critic, cuda=cuda
                            )

                        # Within one row, scores must be finite even when
                        # visits are missing or too few slots are available.
                        with self.assertRaisesRegex(ValueError, "row 1$"):
                            read(scores, visits=counts, critic=conflict, cuda=cuda)
                        with self.assertRaisesRegex(ValueError, "row 1$"):
                            read(
                                scores,
                                elite=2,
                                eligible=mask,
                                critic=conflict,
                                cuda=cuda,
                            )
