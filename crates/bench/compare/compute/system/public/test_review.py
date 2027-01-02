"""Exercise both projection results without training or reading a saved run."""

import tempfile
import unittest
from pathlib import Path

import review


def example(single, pair):
    def score(fused):
        return "26800000" if fused else "00000000"

    def loss(negative):
        return "3b2aaaab" if negative else "00000000"

    lines = []
    for rule, reduced in review.MODES:
        a = single and rule == "Double"
        b = pair and rule == "Double"
        lines.append(
            "\t".join(
                [
                    "dqn",
                    rule,
                    reduced,
                    "3e000000",
                    "26000000",
                    score(single),
                    score(pair),
                    "be000000" if a else "26000000",
                    "be000000" if b else "26000000",
                    loss(a),
                    loss(b),
                    str(int(a != b)),
                    "10",
                ]
            )
        )
    for i, negative in enumerate([single, pair]):
        lines.append(
            f"plan\t{i}\t3e000000\t{score(single)}\t{score(pair)}\t{loss(negative)}\t6"
        )
    return "\n".join(lines) + "\n"


class Public(unittest.TestCase):
    def test_matching_or_different_effective_rounding(self):
        for single in [False, True]:
            for pair in [False, True]:
                movements, plans = review.check(example(single, pair), True)
                self.assertEqual(movements[0][1:], (False, False, 0))
                self.assertEqual(movements[2][1], single != pair)
                self.assertEqual(plans[0] != plans[1], single != pair)

    def test_wrong_label_gradient_or_restart(self):
        original = example(False, True)
        for old, new in [
            ("be000000", "26000000"),
            ("3b2aaaab", "3b2aaaaa"),
            ("26800000", "7f800000"),
            ("\t1\t10\n", "\t0\t10\n"),
            ("\t10\n", "\t9\n"),
            ("\t6\n", "\t5\n"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                review.check(original.replace(old, new, 1), True)
        with self.assertRaises(ValueError):
            review.check(original, False)

    def test_plan_is_independent_but_recorded_match_requires_equality(self):
        original = example(False, True)
        fresh = (
            original.partition("plan")[0]
            + "plan"
            + example(True, False).partition("plan")[2]
        )
        review.check(fresh, True)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            review.check(fresh, True, recorded=True)
        altered = original.replace("plan\t0\t3e000000", "plan\t0\t3df00000")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            review.check(altered, True)

    def test_no_partial_or_unverified_archive(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "records"
            with self.assertRaisesRegex(ValueError, "missing"):
                review.review(root)
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                review.review(root)
            for arch in review.ARCHES:
                for mode in review.BUILDS:
                    (root / f"{arch}-{mode}.tsv").write_text(example(True, True))
            with self.assertRaisesRegex(ValueError, "changed"):
                review.review(root)


if __name__ == "__main__":
    unittest.main()
