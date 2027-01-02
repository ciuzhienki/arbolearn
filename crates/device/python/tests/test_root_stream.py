"""Large paired inputs keep row order and the scalar eligibility contract."""

import unittest

from arbolearn_native import RootBatch, root_targets, root_values

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional NumPy")
class RootStream(unittest.TestCase):
    def test_values_match_reuse_even_across_partial_blocks(self):
        shape = 2045, 257
        rng = np.random.default_rng(967)
        scores = rng.normal(size=shape).round(1)
        payoff = rng.normal(size=shape)
        counts = rng.integers(0, 1 << 32, size=shape, dtype=np.uint32)
        legal = rng.uniform(size=shape) > 0.5
        legal[:, :4] = True
        legal[:, -1] = False
        scores[:, -1] = np.inf
        # Include both finite and nonfinite padding in the other column.
        payoff[::2, -1] = np.nan
        batch = RootBatch(scores, critic=payoff, eligible=legal, counts=counts)
        for rule in [
            {"argmax": True},
            {"epsilon": 0.2},
            {"epsilon": 1.0},
            {"elite": 3},
            {"temperature": 1.23},
            {"use_visits": True},
        ]:
            expected = batch.values(arrays=True, **rule)
            options = {"visits": counts} if "use_visits" in rule else rule
            actual = root_values(
                scores,
                critic=payoff,
                eligible=legal,
                workers=4,
                arrays=True,
                **options,
            )
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(actual.flags.writeable)
            full = root_targets(
                scores,
                critic=payoff,
                eligible=legal,
                workers=4,
                arrays=True,
                **options,
            )
            np.testing.assert_array_equal(full.value, expected)
            np.testing.assert_array_equal(
                full.policy, batch.targets(arrays=True, **rule).policy
            )
            self.assertFalse(full.policy.flags.writeable)

    def test_selected_payoff_uses_original_slot_even_in_partial_blocks(self):
        rows, width = 1025, 513
        scores = np.full((rows, width), -7.0)
        scores[:, [1, 65, 512]] = 1.0
        payoff = np.full_like(scores, -8.0)
        payoff[:, [1, 65, 512]] = [-0.0, 3.0, 8.0]
        mask = np.full_like(scores, 128, dtype=np.uint8).view(bool)
        mask[1::2, 1] = False
        payoff[1::2, 1] = np.nan
        for workers in (1, 4):
            options = {
                "eligible": mask,
                "critic": payoff,
                "workers": workers,
                "arrays": True,
                "argmax": True,
            }
            values = root_values(scores, **options)
            np.testing.assert_array_equal(
                values, np.where(np.arange(rows) % 2, 3.0, -0.0)
            )
            self.assertTrue(np.signbit(values[::2]).all())

            # An invalid losing payoff in an earlier block takes
            # precedence over the missing support in the last row.
            payoff[789, 110] = np.inf
            mask[-1] = False
            with self.assertRaisesRegex(ValueError, "row 789$"):
                root_values(scores, **options)
            payoff[789, 110] = -8.0
            with self.assertRaisesRegex(ValueError, "root 1024$"):
                root_values(scores, **options)
            mask[-1] = True

    def test_visit_mean_accepts_all_nonzero_mask_bytes(self):
        for width in (*range(8, 17), 23, 24, 31, 64, 257):
            shape = (5, width)
            raw = np.resize(np.array([128, 255, 0, 2, 1], dtype=np.uint8), shape)
            valid = raw != 0
            scores = np.where(valid, 1.0, np.inf)
            counts = np.full(shape, 3, dtype=np.uint32)
            counts[:, -1] = 0
            weights = np.where(valid, counts, 0)
            policy = weights / weights.sum(axis=1, keepdims=True)
            payoff = np.where(valid, np.arange(width), np.nan)
            opts = {
                "visits": counts,
                "eligible": raw.view(bool),
                "arrays": True,
                "workers": 1,
            }
            for critic in (payoff, None):
                result = root_targets(scores, critic=critic, **opts)
                expected = (
                    policy @ np.arange(width) if critic is not None else np.ones(5)
                )
                np.testing.assert_array_equal(result.policy, policy)
                np.testing.assert_allclose(result.value, expected, rtol=1e-14)
                values = root_values(scores, critic=critic, **opts)
                np.testing.assert_array_equal(result.value, values)
            raw[3, -1] = 128
            scores[3, -1] = 0
            payoff[3, -1] = np.nan
            for read in (root_values, root_targets):
                with self.assertRaisesRegex(ValueError, "row 3$"):
                    read(scores, critic=payoff, **opts)

    def test_single_table_expectations_match_parallel_dense_output(self):
        for width in (31, 32, 33, 64, 127, 512):
            shape = (1345, width)
            rng = np.random.default_rng(20261224 + width)
            scores = rng.normal(size=shape)
            counts = rng.integers(0, 100, size=shape, dtype=np.uint32)
            mask = rng.random(shape) > 0.3
            mask[:, 0] = True
            counts[:, 0] = 1
            scores[~mask] = np.nan
            scores[1] = -0.0
            opts = {"visits": counts, "eligible": mask, "arrays": True}
            expected = root_targets(scores, workers=4, **opts).value
            for workers in (1, 2, 3, 4):
                actual = root_values(scores, workers=workers, **opts)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(np.signbit(actual[1]))
            counts[100, 0] = 0
            scores[100, 0] = np.nan
            scores[101, 0] = np.inf
            for workers in (1, 2, 3, 4):
                with self.assertRaisesRegex(ValueError, "row 100$"):
                    root_values(scores, workers=workers, **opts)

    def test_first_bad_global_row_even_with_zero_count(self):
        shape = 1025, 513
        scores = np.ones(shape)
        payoff = np.ones(shape)
        counts = np.ones(shape, dtype=np.uint32)
        legal = np.ones(shape, dtype=bool)

        def read(workers):
            root_values(
                scores,
                critic=payoff,
                eligible=legal,
                visits=counts,
                workers=workers,
                arrays=True,
            )

        for workers in (1, 2, 3, 4):
            counts.fill(1)
            legal.fill(True)
            with self.subTest(workers=workers):
                counts[:, -1] = 0
                scores[-1, -1] = np.nan
                payoff[779, -1] = np.inf
                with self.assertRaisesRegex(ValueError, "row 779"):
                    read(workers)
                legal[779, -1] = False
                with self.assertRaisesRegex(ValueError, "row 1024"):
                    read(workers)
                legal[-1, :] = False
                with self.assertRaisesRegex(ValueError, "root 1024"):
                    read(workers)
                legal[-1, 0] = True
                counts[-1, 0] = 0
                with self.assertRaisesRegex(ValueError, "root 1024"):
                    read(workers)

    def test_masked_peaks_preserve_the_first_signed_zero_and_error(self):
        rows, width = 1025, 513
        scores = np.full((rows, width), -7.0)
        raw = np.full_like(scores, 88, dtype=np.uint8)
        mask = raw.view(np.bool_)
        scores[:, [1, 8, 512]] = [-0.0, 0.0, -0.0]
        scores[:, 0] = np.nan
        mask[:, 0] = False
        mask[1::2, 1] = False
        for options in ({}, {"elite": 1}, {"argmax": True}):
            for workers in (1, 4):
                mode = dict(options, eligible=mask, workers=workers, arrays=True)
                result = root_values(scores, **mode)
                np.testing.assert_array_equal(result, 0.0)
                np.testing.assert_array_equal(
                    np.signbit(result), np.arange(rows) % 2 == 0
                )
                scores[788, 511] = -np.inf
                mask[-1] = False
                with self.assertRaisesRegex(ValueError, "row 788"):
                    root_values(scores, **mode)
                scores[788, 511] = -7.0
                with self.assertRaisesRegex(ValueError, "root 1024"):
                    root_values(scores, **mode)
                mask[-1, 1:] = True

    def test_serial_maximum_tiles_share_ties_and_report_absolute_rows(self):
        # Odd widths place the final maximum in a partial block.
        rows, width = 1027, 65
        q = np.full((rows, width), -1.0)
        q[:, [0, 16, 64]] = np.array([-0.0, 0.0, -0.0])
        payoffs = np.full_like(q, -7.0)
        payoffs[:, [0, 16, 64]] = [2.0, 1.0, 6.0]
        legal = np.full_like(q, 191, dtype=np.uint8).view(np.bool_)
        legal[:, 16] = False
        payoffs[:, 16] = np.nan
        q[::2, 16] = np.inf
        for options, best in (({}, 4.0), ({"elite": 1}, 4.0), ({"argmax": True}, 2.0)):
            mode = dict(options, eligible=legal, critic=payoffs, workers=1, arrays=True)
            values = root_values(q, **mode)
            result = root_targets(q, **mode)
            np.testing.assert_array_equal(values, np.full(rows, best))
            np.testing.assert_array_equal(result.value, values)
            expected = np.zeros_like(q)
            expected[:, 0] = 1.0 if best == 2.0 else 0.5
            expected[:, 64] = 1.0 - expected[:, 0]
            np.testing.assert_array_equal(result.policy, expected)

            payoffs[-2, 12] = -np.inf
            legal[-1, :] = False
            for read in (root_targets, root_values):
                with self.assertRaisesRegex(ValueError, f"row {rows - 2}$"):
                    read(q, **mode)
            payoffs[-2, 12] = -7.0
            legal[-1, :] = legal[0]
