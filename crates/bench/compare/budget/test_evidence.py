"""Check fitted payments and validation on synthetic or restored panels."""
# usage: python3 -BS crates/bench/compare/budget/test_evidence.py [--archive] [test options]

import argparse
import itertools
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence
from test_action_cross import case, move, table


def chain(a, b, visits=(39, 39)):
    # Expand the individual bootstraps instead of using a geometric sum.
    n, m = visits

    def prediction(hit, critic, count):
        return sum((critic - hit) * 0.9**i for i in range(count)) / count

    difference = prediction(a[1], b[1], m) - prediction(a[0], b[0], n)
    return SimpleNamespace(
        n_short=n,
        n_long=m,
        predictions=difference * 9 / 16,
        fit_gap=(a[1] - a[0]) * 9 / 16,
        choices=0,
        chance=0,
    )


def payment_tails(pair, fit):
    # Compare integer products to the seven-fraction threshold in `crates/validation/src/evidence.rs`.
    def passes(wins, losses):
        fractions = (1, 2, 4, 8, 16, 32, 56)
        total = sum((64 + f) ** wins * (64 - f) ** losses for f in fractions)
        return total >= 20 * len(fractions) * 64 ** (wins + losses)

    n = evidence.DRAWS
    a, b = pair["a_short"], pair["a_long"]
    reused = sum(
        math.comb(b, k) * math.comb(n - b, a - k)
        for k in range(max(0, a + b - n), min(a, b) + 1)
        if passes(b - k, a - k)
    ) / math.comb(n, a)

    # Only this offline calculation uses true returns. Payments start after the commitment.
    mass = sum(evidence.GAMMA**t for t in range(1, evidence.archive.HORIZON))
    s, long = fit.j8 / mass, fit.j128 / mass
    p, q = long * (1 - s), s * (1 - long)
    fresh = math.fsum(
        math.comb(n, w)
        * math.comb(n - w, lost)
        * p**w
        * q**lost
        * (1 - p - q) ** (n - w - lost)
        for w in range(n + 1)
        for lost in range(n - w + 1)
        if passes(w, lost)
    )
    return reused, fresh


def analyze(cases, states):
    summary, pairs = evidence.analyze(cases, states)
    cases.seek(0)
    fits = {
        row.seed: row
        for _, row in evidence.archive.records(cases, evidence.archive.FIT)
        if row.task == "Contracts"
    }
    tails = {r["seed"]: payment_tails(r, fits[r["seed"]]) for r in pairs}
    return summary, pairs, tails


class Evidence(unittest.TestCase):
    archive = False

    def test_identical_totals_can_have_a_strictly_positive_search_gap(self):
        for critic in [(14, 11), (11, 8)]:
            row = chain((11, 14), critic)
            self.assertGreater(evidence.margin(row), 0)
            self.assertEqual(evidence.payments(11 * 9 / 16, row), (11, 14, -3))

    def test_unequal_visits_need_separate_bootstrap_weights(self):
        row = chain((8, 12), (14, 14), (15, 39))
        self.assertEqual(evidence.payments(4.5, row), (8, 12, 0))
        with self.assertRaisesRegex(ValueError, "payment count"):
            evidence.payments(4.6, row)
        row.predictions += 0.001
        with self.assertRaisesRegex(ValueError, "critic count"):
            evidence.payments(4.5, row)

    def test_subset_check_catches_cancellation_between_terms(self):
        terms = [-1.0, 0.75, 0.25]
        row = SimpleNamespace(
            n_short=1, fit_gap=0.5, predictions=-1.0, choices=0.75, chance=0.25
        )
        gaps = [0.5 + sum(v) for v in itertools.product(*[(0, x) for x in terms])]
        self.assertEqual(evidence.margin(row), min(gaps))
        self.assertLess(evidence.margin(row), 0)

    @patch.object(evidence.archive, "FITS", 2)
    def check_synthetic_panels(self):
        # The fitted winner loses on the first panel and wins with unequal visits on the second.
        fits, states = [], []
        for panel, a, b, visits, j8, j128 in (
            (9000, (3, 13), (13, 3), (39, 39), 6.75, 2.25),
            (9001, (8, 12), (14, 14), (15, 39), 2.25, 6.75),
        ):
            row = chain(a, b, visits)
            fit = case(
                "Contracts",
                panel,
                changed=1,
                j8=j8,
                j128=j128,
                q_j=j128,
                f_j=j128,
                t_j=max(j8, j128),
                model_j8=a[0] * 9 / 16,
                model_f_j=a[1] * 9 / 16,
            )
            fits.append(fit)
            states.append(
                move(
                    task=fit.task,
                    panel=panel,
                    seed=fit.seed,
                    q_gap=row.fit_gap + row.predictions,
                    true_gap=j128 - j8,
                    contribution=j128 - j8,
                    **vars(row),
                )
            )
            for task in evidence.archive.TASKS:
                if task != "Contracts":
                    fits.append(case(task, panel))
                fits.append(case(task, panel, 1))
        summary, pairs, tails = analyze(
            table(evidence.archive.FIT, fits), table(evidence.archive.STATE, states)
        )
        self.assertEqual(
            [(r["n_short"], r["n_long"], r["pooled_gap"]) for r in pairs],
            [(39, 39, 0), (15, 39, 4)],
        )
        # Fresh trials have win, loss and tie probabilities (1, 9, 6) / 16 or (9, 1, 6) / 16.
        self.assertEqual(tails[9000000][0], 13 / 14)
        self.assertAlmostEqual(tails[9000000][1], 1.3822850143696032e-9, places=15)
        self.assertEqual(tails[9001000][0], 0)
        self.assertAlmostEqual(tails[9001000][1], 0.3880891508688201)
        selected = [
            (r["fits"], r["wins"], r["losses"], r["mean_vs_short"])
            for r in summary
            if r["task"] == "Contracts" and r["cohort"] == "all_subsets"
        ]
        self.assertEqual(selected, [(2, 0, 1, -2.25), (2, 1, 0, 2.25)])

    def test_both_panels_keep_losses_and_unequal_allocations(self):
        if not self.archive:
            self.check_synthetic_panels()
            return
        folder = Path(__file__).resolve().parents[4] / "docs/performance/budget/data"
        with (
            (folder / "action-cross-cases.csv").open() as cases,
            (folder / "action-cross-states.csv").open() as states,
        ):
            summary, pairs, tails = analyze(cases, states)
        witness = next(r for r in pairs if r["seed"] == 9000212)
        fields = ("short", "long", "n_short", "n_long", "a_short", "a_long")
        self.assertEqual(tuple(witness[k] for k in fields), (1, 7, 39, 39, 2, 10))
        self.assertEqual(tails[9000212][0], 3 / 8)
        self.assertAlmostEqual(tails[9000212][1], 0.0003793286806918478)
        for harmful, expected in [
            (True, (0.375, 0.005750577157904086)),
            (False, (0.0, 0.5480172737547399)),
        ]:
            group = [
                tails[r["seed"]] for r in pairs if (r["actual_gain"] < 0) == harmful
            ]
            for values, target in zip(zip(*group, strict=True), expected, strict=True):
                self.assertAlmostEqual(sum(values), target)
        self.assertEqual(len(pairs), 105)
        self.assertEqual(sum(r["n_short"] != r["n_long"] for r in pairs), 3)
        for panel in [9000, 9001]:
            rows = [r for r in pairs if r["panel"] == panel and r["pooled_gap"] == 0]
            self.assertEqual(len(rows), 22)
            self.assertEqual(sum(r["actual_gain"] < 0 for r in rows), 11)
            self.assertTrue(all(r["n_short"] == r["n_long"] == 39 for r in rows))
            self.assertTrue(all(r["a_long"] > r["a_short"] for r in rows))
        for task, expected in [
            ("Cliff", (3, 0)),
            ("Lake", (180, 25)),
            ("Contracts", (105, 48)),
        ]:
            rows = [
                r for r in summary if r["task"] == task and r["cohort"] == "all_subsets"
            ]
            self.assertEqual(
                (sum(r["selected"] for r in rows), sum(r["losses"] for r in rows)),
                expected,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--archive",
        action="store_true",
        help="require both archived action-cross CSV files",
    )
    args, remaining = parser.parse_known_args()
    Evidence.archive = args.archive
    unittest.main(argv=[sys.argv[0], *remaining])
