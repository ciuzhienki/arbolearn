"""Check the frozen panels, action rules, and replacement criteria."""

import unittest
from io import StringIO
from unittest.mock import Mock, patch

import review
from truth import reset_return, transition


def action_trace(rule):
    entry = {
        "seed": 31835145,
        "rule": rule,
        "state": 0,
        "scale": 1,
        "Q": 2,
        "V": 0,
        "R": 1,
        "P": 1,
    }
    for field, values in (
        ("n", [48, 48, 16, 16]),
        ("q", [0, -0.3, 0.05, -4]),
        ("p", [0.25, 0.55, 0.1, 0.1 + 2**-25]),
    ):
        for i, x in enumerate(values):
            entry[field + str(i)] = x
    return entry


def fit_for(entry):
    return {"p" + entry["rule"] + c: str(entry[c]) for c in "QVRP"}


class Readout(unittest.TestCase):
    @patch.object(review, "N", 1)
    @patch.object(review, "TASKS", ("Cliff",))
    def test_joined_panels_keep_action_rows_beside_the_correct_fit(self):
        header = (
            "read,task,seed,trust,draws,roots,a_rows,m_rows,AQ,AV,AR,AP,MQ,MV,MR,MP,"
            "pAQ,pAV,pAR,pAP,pMQ,pMV,pMR,pMP\n"
            "choice,seed,rule,state,action,visits,value,prior,scale,Q,V,R,P\n"
        )
        choice = "choice,31835145,M,0,2,16,0.05,0.1,1,2,0,1,1\n"
        start, end = review.CLIFF[:2]
        a = f"read,Cliff,{start}" + ",1" * 21 + "\n"
        b = f"read,Cliff,{end}" + ",1" * 21 + "\n"

        def read(log):
            path = Mock()
            path.open.return_value = StringIO(log)
            return review.load(path, [start, end])

        fits, traces = read(header + choice + a + header + b)
        self.assertEqual(set(fits), {("Cliff", start), ("Cliff", end)})
        self.assertEqual(traces[start, "M", 0]["q2"], "0.05")
        for bad in (
            a + header + b,
            header + a + a + header + b,
            header + choice + choice + a + header + b,
            header + a + header + choice + b,
            header + a + header,
        ):
            with self.assertRaises(ValueError):
                read(bad)

    def test_maximum_visits_and_scores_use_separate_action_sets(self):
        row = action_trace("M")
        self.assertEqual(review.verify_trace(row, fit_for(row)), row)
        for edit in (
            {"n0": 47, "n1": 49},
            {"p0": 0.251},
            {"q2": float("nan")},
            {"V": 2},
            {"P": 0},
            {"Q": 1},
            {"R": 2},
        ):
            bad = row | edit
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                review.verify_trace(bad, fit_for(bad))
        close = row | {"q2": review.TOL, "Q": 0}
        self.assertEqual(review.verify_trace(close, fit_for(close))["Q"], 0)
        with self.assertRaises(ValueError):
            review.verify_trace(row, fit_for(close))

    def test_the_stored_prior_must_match_across_trees(self):
        a, m = action_trace("A"), action_trace("M")
        m.update(p0=0.24, p1=0.56)
        traces = {(r["seed"], r["rule"], 0): r for r in (a, m)}
        with self.assertRaisesRegex(ValueError, "changed prior"):
            next(review.verify_roots(a["seed"], traces, fit_for(a) | fit_for(m)))

    def test_score_replay_covers_terminals_falls_and_forced_payments(self):
        self.assertEqual(transition(False, 14, 2), (1 / 3, 14, 15, 10))
        self.assertEqual(transition(True, 29, 3), (-34, 17, 28, 36))
        self.assertAlmostEqual(reset_return("Cliff", 1, "3" * 37 + "x" * 11), -10)
        self.assertAlmostEqual(
            reset_return("Contracts", 31845000, "000000000"), 8.16116495176356
        )

    def test_aliases_preserve_the_complete_policy_and_return(self):
        meta = {"roots": 1, "trust": 1, "draws": 128, "visited_a": 8, "visited_m": 8}
        raw = dict(seed=31845000, a_rows=128, m_rows=128, **meta)
        for arm in review.ARMS:
            raw[arm], raw["p" + arm] = 8.16116495176356, "000000000"

        def unpack(source=None, saved=None, ref=None):
            return review.unpack(
                "Contracts", raw["seed"], meta, ref or {}, source, saved
            )

        fit, saved = unpack(raw)
        self.assertEqual(saved["MR"], "AQ")
        self.assertEqual(unpack(saved=saved), (fit, saved))
        with self.assertRaisesRegex(ValueError, "forward"):
            unpack(saved=saved | {"AQ": "AP"})
        with self.assertRaisesRegex(ValueError, "reset return"):
            unpack(raw | {"AQ": 2.0})
        with self.assertRaisesRegex(ValueError, "crossover mismatch"):
            unpack(raw, ref=fit | {"AQ": 2.0})

    def test_average_the_two_orders_before_subtracting_the_ordinary_effect(self):
        fit = {"AQ": 1, "AV": 4, "AR": 6, "AP": 11, "MQ": 2, "MV": 1, "MR": 8, "MP": 3}
        parts = review.decompose(fit)
        self.assertEqual((parts["A_visits"], parts["A_score"]), (4, 6))
        self.assertEqual((parts["M_visits"], parts["M_score"]), (-3, 4))
        self.assertEqual((parts["gap_visits"], parts["gap_score"]), (-7, -2))
        self.assertEqual(parts["gap_play"], -9)

    def test_count_loss_switches_against_ap_and_compare_means_against_mp(self):
        first = min(review.FRESH)
        output = {
            k: [] for k in ("policies", "effects", "remove", "screen", "switches")
        }
        pairs = [(-4, 0), (-2, -2), (1, -3), (0, -review.TOL)]
        rows = [
            dict.fromkeys(review.ARMS, 0) | {"seed": i, "MP": p, "MQ": q}
            for i, (p, q) in enumerate(pairs, first)
        ]
        review.panel("Cliff", first, rows, output)
        result, seeds = output["screen"][0], output["switches"][0]
        self.assertEqual((result["losses"], result["mp_losses"]), (2, 2))
        self.assertEqual((seeds["avoided"], seeds["new"]), (str(first), str(first + 2)))
        self.assertEqual((result["avoided"], result["new"]), (1, 1))
        self.assertAlmostEqual(result["mean"], -review.TOL / 4)
        self.assertAlmostEqual(result["downside"], (5 + review.TOL) / 4)
        self.assertEqual(result["mp_downside"], 1.5)
        self.assertTrue(result["pass"])
        baseline = {"losses": 2, "downside": 1.5}
        boundary = {"mean": -2, "se": 1}
        self.assertTrue(all(review.screen(boundary, baseline, baseline).values()))
        failed = review.screen(
            {"mean": -2.1, "se": 1}, {"losses": 3, "downside": 2}, baseline
        )
        self.assertFalse(any(failed.values()))


if __name__ == "__main__":
    unittest.main()
