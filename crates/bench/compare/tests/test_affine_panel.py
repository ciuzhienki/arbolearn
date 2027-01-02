"""Paired root orders for the same binary affine search."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

import affine
import affine_wide
from _regression.workloads import (
    ALTERNATIVE_CASES,
    CASES,
    PANEL_CASES,
    ROOT_CASES,
    TREE_CASES,
)
from regression import check_outputs, parse_args, requested


class AffinePanels(unittest.TestCase):
    def test_inputs_are_balanced_reproducible_and_not_a_repeated_edge(self):
        for n in [1, 2, 3, 64, 65, 257, 1023]:
            with self.subTest(n=n):
                ordinary = affine.panel(n, 793, shuffled=False)
                shuffled = affine.panel(n, 793, shuffled=True)
                np.testing.assert_array_equal(
                    shuffled, affine.panel(n, 793, shuffled=True)
                )
                np.testing.assert_array_equal(
                    ordinary, shuffled[np.argsort(shuffled[:, 0])]
                )
                x, t = ordinary.T
                self.assertEqual(ordinary.dtype, np.float64)
                self.assertTrue(np.all(t == 1.0) and np.all(np.abs(x) < 1.0))
                self.assertTrue(np.all(np.diff(x) > 0.0))
                self.assertEqual(np.count_nonzero(x == 0), n % 2)
                np.testing.assert_array_equal(x, -x[::-1])
                self.assertTrue(np.all(np.ldexp(x, 24) % 1 == 0.0))
                if n >= 64:
                    self.assertFalse(np.array_equal(ordinary, shuffled))
                    self.assertFalse(
                        np.array_equal(ordinary, affine.panel(n, 794, shuffled=False))
                    )

    def test_invalid_inputs_fail_before_allocating(self):
        for n, seed, flag in [
            (0, 4, True),
            (False, 1, False),
            (3.5, 1, False),
            (1 << 25, 0, True),
            (5, -1, True),
            (5, True, True),
            (5, 3.5, True),
            (5, 9, 1),
        ]:
            with self.subTest(n=n, seed=seed, flag=flag), self.assertRaises(ValueError):
                affine.panel(n, seed, shuffled=flag)

    def test_explicit_cases_keep_the_original_default_and_use_their_seed(self):
        self.assertEqual(parse_args([]).case, list(CASES))
        names = list(PANEL_CASES)
        cases = requested(parse_args(["--case", *names]))
        self.assertEqual(list(cases), names)
        with patch.object(affine, "jax_call", return_value=None) as mock:
            for case in [CASES["forest"], *cases.values()]:
                self.assertEqual(case.units, ("visits", case.rows * case.width))
                case.build("jax", None, 33)
                x, _, options = mock.call_args.args
                expected = (
                    affine.inputs(65)
                    if case.operation == "affine"
                    else affine.panel(
                        case.rows, 33, shuffled=case.operation == "affine-shuffled"
                    )
                )
                np.testing.assert_array_equal(x, expected)
                self.assertEqual(options["budget"], case.width)
                self.assertEqual(options["max_depth"], 24)
                self.assertEqual(options["candidates"], 16)
                self.assertEqual(options["rule"], "tracking")

    def test_rule_panel_holds_models_fixed_and_checks_all_action_columns(self):
        self.assertNotIn("tree", CASES["forest"].metadata())
        cases = requested(parse_args(["--case", *TREE_CASES, "--workers", "2"]))
        self.assertEqual(len(cases), 9)
        for kind in ("binary", "multi", "wide"):
            expected = None
            for rule in ("uct", "tracking", "puct"):
                case = cases[f"{rule}-{kind}"]
                self.assertEqual(case.workers, 2)
                self.assertEqual(case.metadata()["tree"]["rule"], rule)
                with patch.object(affine, "jax_call", return_value=None) as build:
                    case.build("jax", None, 73)
                    roots, params, options = build.call_args.args
                    self.assertEqual(options["rule"], rule)
                    self.assertEqual(roots.shape, (case.rows, case.tree.features))
                    self.assertEqual(params[1].size, case.tree.actions)
                    if expected is not None:
                        for x, y in zip(expected, (roots, *params), strict=True):
                            np.testing.assert_array_equal(x, y)
                    expected = (roots, *params)
                    case.build("jax", None, 521)
                    self.assertFalse(np.array_equal(roots, build.call_args.args[0]))
                b, a = case.rows, case.tree.actions
                result = [
                    np.zeros(b, dtype=int),
                    np.zeros((b, a), dtype=int),
                    np.zeros((b, 1)),
                    np.zeros((b, a)),
                    np.zeros((b, 1)),
                    np.zeros((b, a, 1)),
                ]
                result[1][:, 0] = case.width
                with self.assertRaisesRegex(ValueError, "improved probabilities"):
                    check_outputs(case, result, result)
                result[3][:, 0] = 1.0
                self.assertEqual(len(check_outputs(case, result, result)), 6)
                result[-1] = result[-1][:, :-1]
                with self.assertRaisesRegex(ValueError, "qvalues"):
                    check_outputs(case, result, result)

    def test_independent_references_preserve_each_root_contract_before_packing(self):
        self.assertEqual(len(ROOT_CASES), len(TREE_CASES))
        self.assertEqual(len(ALTERNATIVE_CASES), 2 * len(TREE_CASES))
        with patch.object(affine, "jax_call") as call:
            for key, case in (TREE_CASES | ROOT_CASES).items():
                indexed, alternative = {}, {}
                case.build("jax", None, 17, metadata=indexed)
                x, params, settings = call.call_args.args
                self.assertEqual(
                    settings["candidates"], 0 if key.startswith("root-") else 16
                )
                self.assertEqual(
                    settings["c"], 2.0 if case.tree.rule == "uct" else 1.25
                )
                name = "packed" if case.operation == "affine-random" else "formula"
                other = ALTERNATIVE_CASES[f"{key}-{name}"]
                self.assertNotEqual(case.metadata(), other.metadata())
                other.build("jax", None, 17, metadata=alternative)
                y, packed, options = call.call_args.args
                self.assertEqual(indexed, alternative)
                self.assertEqual(len(indexed["workload_sha256"]), 64)
                np.testing.assert_array_equal(y, x)
                self.assertEqual(options, settings)
                if name == "formula":
                    self.assertIs(call.call_args.kwargs["step"], affine.formula)
                    np.testing.assert_array_equal(packed[0], params[0])
                else:
                    self.assertIs(call.call_args.kwargs["step"], affine_wide.packed)
                    # Multiplying by the packed matrix must preserve every action's transition and reward, including the final slot.
                    states = affine.features(np, y)
                    all_heads = (states @ packed[0]).reshape(
                        len(y), case.tree.actions, -1
                    )
                    for action, weight in enumerate(params[0]):
                        np.testing.assert_array_equal(
                            all_heads[:, action], states @ weight
                        )
                direct = other._replace(tree=other.tree._replace(candidates=1))
                limited = {}
                direct.build("jax", None, 17, metadata=limited)
                self.assertNotEqual(indexed, limited)

    def test_matrix_predictions_match_the_independent_scalar_formulas(self):
        def pack(*parts):
            return parts

        weights, discounts, head = affine.coefficients()
        for shuffled in (False, True):
            x = affine.panel(65, 11, shuffled=shuffled)
            for action in (0, 1):
                a = np.full(len(x), action, dtype=np.int32)
                pred, reward, discount = affine.scalar_step(np, pack, pack, x, a)
                y = affine.features(np, x) @ weights[action]
                expected = affine.prediction(np, pack, head, y[:, :-1])
                for left, right in zip(pred, expected, strict=True):
                    np.testing.assert_array_equal(left, right)
                np.testing.assert_array_equal(reward, y[:, -1:])
                np.testing.assert_array_equal(discount, discounts[a])

    @unittest.skipUnless(
        importlib.util.find_spec("arbolearn_native"), "needs the Rust extension"
    )
    def test_first_visit_and_full_tree_oracle_are_invariant_to_order(self):
        for budget in (1, 16, 17, 45):
            canonical = None
            for name in ("ordered-65", "shuffled-65"):
                case = PANEL_CASES[name]._replace(width=budget)
                expected = case.build("numpy", None, 7)()
                result = case.build("rust", None, 7)()
                check_outputs(case, result, expected)
                x = affine.panel(case.rows, 7, shuffled=name.startswith("shuffled"))[
                    :, 0
                ]
                # Independent identities for two legal positive-prior moves.
                # Both receive full rounds. One moves ahead on an odd budget.
                rows = np.arange(case.rows)
                counts = result.visits
                q = result.qvalues[:, :, 0]
                np.testing.assert_array_equal(counts.sum(1), budget)
                np.testing.assert_array_equal(counts.min(1), budget // 2)
                np.testing.assert_array_equal(
                    counts[rows, result.action], (budget + 1) // 2
                )
                # Root evaluation is one extra observation. The training target instead weights the completed Q values by the improved policy.
                for actual, reference in (
                    (result.value[:, 0], (0.25 + (q * counts).sum(1)) / (budget + 1)),
                    (result.improved.sum(1), 1.0),
                    (result.policy_value[:, 0], (q * result.improved).sum(1)),
                ):
                    np.testing.assert_allclose(actual, reference, rtol=0, atol=2e-12)
                if budget == 1:
                    # At x=0 the first legal move wins. A missing Q has only the root observation and its sibling's return available.
                    chosen = (x < 0).astype(int)
                    first = np.abs(x) + 7 / 64
                    np.testing.assert_array_equal(result.action, chosen)
                    np.testing.assert_array_equal(q[rows, chosen], first)
                    np.testing.assert_array_equal(
                        q[rows, 1 - chosen], (0.25 + first) / 2
                    )
                order = np.argsort(x)
                aligned = tuple(field[order] for field in result)
                if canonical is not None:
                    check_outputs(case, aligned, canonical)
                canonical = aligned
