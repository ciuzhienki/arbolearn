"""Check paired budget attribution on small, deterministic tables."""

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import action_cross as study


def case(task="Lake", panel=9000, offset=0, **fields):
    legal, _, samples, trust = study.TASKS[task]
    n = len(legal)
    row = SimpleNamespace(
        panel=panel,
        task=task,
        seed=panel * 1000 + offset,
        trust=trust,
        draws_a=samples,
        draws_b=samples,
        roots=n,
        rows8=8 * n,
        rows128=128 * n,
        changed=0,
        missing=0,
        tail_bound=study.BOUND,
        **dict.fromkeys(study.SCORES, 0),
        **dict.fromkeys(study.BOUNDS[3:], 0),
        min_f=0,
        min_t=0,
    )
    vars(row).update(fields)
    return row


def move(**fields):
    row = SimpleNamespace(
        panel=9000,
        task="Lake",
        seed=9000000,
        state=0,
        short=1,
        long=2,
        n_short=2,
        n_long=60,
        q_gap=0.5,
        predictions=0.5,
        choices=-0.25,
        chance=0.125,
        fit_gap=0.125,
        true_gap=-0.25,
        visits=1,
        contribution=-0.25,
    )
    vars(row).update(fields)
    return row


def table(header, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=header)
    writer.writeheader()
    writer.writerows(vars(r) for r in rows)
    stream.seek(0)
    return stream


class Effects(unittest.TestCase):
    def setUp(self):
        self.fit = case(changed=1, j8=0.5, j128=0.25, q_j=0.25, f_j=0.25, t_j=0.5)

    def test_reconstruct_a_loss_with_weighted_signed_terms(self):
        fit = case(changed=1, j8=0.5, j128=0, q_j=0, f_j=0, t_j=0.5)
        metrics = study.measurements(fit, [move(visits=2, contribution=-0.5)])
        self.assertEqual(metrics["downside_L"], [0.5])
        self.assertEqual(metrics["T-F"], [0.5])
        self.assertEqual(metrics["credit_predictions"], [-1])
        self.assertEqual(metrics["credit_choices"], [0.5])
        self.assertEqual(metrics["credit_model"], [-0.75])

    def test_missing_pair_keeps_long_and_retains_credit(self):
        self.fit.missing = 1
        absent = move(n_short=0, **dict.fromkeys(study.TREE))
        values = study.measurements(self.fit, [absent])
        self.assertEqual(values["credit_q"], [])
        self.assertEqual(values["credit_missing"], [-0.25])
        self.fit.q_j = self.fit.j8
        with self.assertRaisesRegex(ValueError, "identical policies"):
            study.measurements(self.fit, [absent])

    def test_selection_uses_strict_sign_even_below_event_tolerance(self):
        study.measurements(self.fit, [move(q_gap=1e-15, predictions=1e-15)])
        with self.assertRaisesRegex(ValueError, "identical policies"):
            study.measurements(self.fit, [move(q_gap=0, predictions=0)])

    def test_unreachable_decision_counts_but_cannot_change_the_long_score(self):
        self.fit.changed = 2
        other = move(state=1, visits=0, contribution=0, q_gap=0, predictions=0)
        rows = [move(), other]
        data = study.measurements(self.fit, rows)
        self.assertEqual(data["unreachable"], [1])
        self.assertEqual(data["credit"], [-0.25, 0])
        self.fit.q_j = 0.35
        with self.assertRaisesRegex(ValueError, "unreachable"):
            study.measurements(self.fit, rows)

    def test_offsetting_contribution_errors_are_not_a_zero_residual(self):
        self.fit.changed = 2
        rows = [move(true_gap=-0.125), move(state=1, true_gap=-0.125, contribution=0)]
        with self.assertRaisesRegex(ValueError, "credit error"):
            study.measurements(self.fit, rows)

    def test_contracts_require_the_better_endpoint_on_each_model(self):
        fit = case(
            "Contracts", changed=1, j8=0.5, j128=0.25, q_j=0.25, f_j=0.25, t_j=0.5
        )
        with self.assertRaisesRegex(ValueError, "fitted endpoint"):
            study.measurements(fit, [move()])
        fit.model_f_j = 0.125
        study.measurements(fit, [move()])

    def test_reject_bad_counts_bounds_and_reconstructions(self):
        for field, value in (
            ("draws_b", 0),
            ("roots", 10),
            ("rows128", 1409),
            ("tail_bound", 0),
            ("credit_error", 1e-7),
            ("min_f", -1e-8),
            ("missing", 1),
        ):
            fit = SimpleNamespace(**vars(self.fit) | {field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.measurements(fit, [move()])
        for field, value in (
            ("state", 5),
            ("long", 1),
            ("n_long", 0),
            ("n_short", 80),
            ("q_gap", None),
            ("choices", 0.25),
            ("true_gap", -0.3),
            ("contribution", -0.5),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.measurements(self.fit, [move(**{field: value})])

    def test_fits_are_paired_before_averaging_and_signs_before_cancellation(self):
        result = study.summarize({6: [1, -2], 9: []})
        self.assertEqual((result["mean"], result["se"]), (-0.5, 0.5))
        self.assertEqual(result["ties"], 1)
        self.assertEqual(result["negative_per_fit"], -1)
        self.assertEqual(result["positive_per_fit"], 0.5)
        self.assertEqual(result["min_mean_omit_one"], -1)
        self.assertEqual(result["max_mean_omit_one"], 0)
        self.assertEqual((result["min_seed"], result["max_seed"]), (6, 9))

    @patch.object(study, "FITS", 2)
    def test_panels_keep_zeroes_and_reject_missing_or_duplicate_rows(self):
        cases = [
            case(task, panel, i)
            for task in study.TASKS
            for panel in study.PANELS
            for i in range(2)
        ]
        cases[0] = self.fit

        def run(fits, moves):
            return study.analyze(table(study.FIT, fits), table(study.STATE, moves))

        rows = run(reversed(cases), [move()])
        losses = [r for r in rows if r["metric"] == "downside_L"]
        self.assertEqual(len(losses), 6)
        self.assertEqual(losses[0]["positive"], 1)
        self.assertEqual(losses[0]["mean"], 0.125)
        self.assertEqual(sum(row["ties"] for row in losses), 11)
        for fits, states in [
            (cases[:-1], [move()]),
            (cases + [cases[1]], [move()]),
            (cases, [move(seed=9000256)]),
            (cases, [move(), move()]),
            (cases, [move(q_gap=float("nan"))]),
        ]:
            with self.assertRaises(ValueError):
                run(fits, states)

    def test_failed_check_writes_no_partial_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fits.csv"
            states = Path(folder) / "states.csv"
            path.write_text(table(study.FIT, [self.fit]).read())
            states.write_text(table(study.STATE, [move()]).read())
            out = io.StringIO()
            with (
                redirect_stdout(out),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                study.main([str(path), str(states)])
            self.assertEqual(out.getvalue(), "")
