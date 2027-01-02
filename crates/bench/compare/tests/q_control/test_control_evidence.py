"""Keep Holm decisions separate from margin and pooled-tail diagnostics."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_evidence
from _regression.paired import apply_holm, compare_blocks, summarize

if __package__:
    from .test_control_table import report
else:
    from test_control_table import report


def comparison(times, *, repeat=100, gated=True, control=False):
    data = report()
    trial = next(iter(data["results"].values()))
    trial["starts"] = [{} for _ in times]
    data["blocks"] = len(times)
    data["gates"]["timing"] = gated
    cases = {op: trial[op] for op in ("train", "infer")}
    for op, case in cases.items():
        data["calls_per_block"][op] = repeat
        native = [[ns] * repeat for ns in times]
        peer = [[100] * repeat for _ in times]
        case["rust"].update(summarize(native, 1))
        case["jax"].update(summarize(peer, 1))
        case["paired"] = compare_blocks(native, peer)
    if gated:
        apply_holm(cases)
    if control:
        data.update(peer="reference", reference_sha256=data["program_sha256"])
        trial.update(
            reference_build=dict(trial["build"]),
            reference_engine=trial["spec"]["engine"],
            reference_inference=trial["spec"]["inference"],
        )
        for key in ("train", "infer", "memory", "setup_ns"):
            trial[key]["reference"] = trial[key].pop("jax")
    return data


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, data, name="test"):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def run_cli(self, *args):
        self.out = io.StringIO()
        with redirect_stdout(self.out), redirect_stderr(io.StringIO()):
            self.code = control_evidence.main(list(args))
        return list(csv.DictReader(io.StringIO(self.out.getvalue())))

    def screen(self, data, margin="0.05"):
        return self.run_cli("--margin", margin, self.save(data))

    def reject(self, *args):
        with self.assertRaises(SystemExit):
            self.run_cli(*args)
        self.assertEqual(self.out.getvalue(), "")

    def test_gate_regression_survives_a_within_margin_result(self):
        data = comparison([105] * 10)
        rows = self.screen(data)
        self.assertEqual(
            [(row["op"], row["metric"]) for row in rows],
            [(op, metric) for op in ("train", "infer") for metric in ("median", "p95")],
        )
        for row in rows:
            self.assertEqual(row["legacy_regression"], "True")
            self.assertEqual(row["family_size"], "4")
            self.assertEqual(row["family_high"], "1.05")
            self.assertEqual(row["status"], "within")
        self.assertTrue(
            all(row["status"] == "outside" for row in self.screen(data, "0"))
        )

    def test_training_evidence_records_resident_optimizer_controls(self):
        data = comparison([95] * 14)
        trial = next(iter(data["results"].values()))
        trial["spec"].update(boundary="fit", group_steps=1)
        trial.update(jax_controls=True, jax_powi=True)
        rows = self.screen(data)
        self.assertEqual(len(rows), 4)
        for row in rows:
            flag = "True" if row["op"] == "train" else ""
            self.assertEqual(row["powi"], flag)
            self.assertEqual(row["jax_controls"], flag)

    def test_one_stalled_pair_changes_only_the_pooled_tail(self):
        median, tail, *_ = self.screen(comparison([90] * 13 + [200]))
        self.assertEqual(median["status"], "within")
        self.assertEqual(tail["status"], "unresolved")
        self.assertEqual(tail["paired_ratio"], "0.9")
        self.assertEqual(tail["family_high"], "0.9")
        self.assertEqual(tail["legacy_regression"], "False")
        self.assertEqual(tail["pooled_ratio"], "2.0")
        self.assertEqual(tail["drop_one_low"], "0.9")
        self.assertIn("pooled_conflict", tail["reasons"])
        self.assertIn("sensitive_to_one_pair", tail["reasons"])

    def test_deleting_a_fast_pair_can_reveal_an_unstable_tail(self):
        # With 20 pairs, exactly 95% of pooled calls are fast. Removing any fast pair exposes the slowest pair.
        _, tail, *_ = self.screen(comparison([90] * 19 + [200]))
        self.assertEqual(tail["family_high"], "0.9")
        self.assertEqual(tail["pooled_ratio"], "0.9")
        self.assertEqual(tail["drop_one_high"], "2.0")
        self.assertEqual(tail["status"], "unresolved")
        self.assertEqual(tail["reasons"], "sensitive_to_one_pair")

    def test_one_sided_holm_can_reject_without_two_sided_bounds(self):
        row = self.screen(comparison([120] * 7))[0]
        self.assertEqual(row["legacy_regression"], "True")
        self.assertEqual(row["family_high"], "")
        self.assertEqual(row["status"], "unresolved")
        self.assertIn("insufficient_pairs", row["reasons"])

    def test_older_report_does_not_gain_unrecorded_evidence(self):
        row = self.screen(report())[0]
        self.assertEqual(row["status"], "unresolved")
        self.assertIn("missing_family_interval", row["reasons"])
        self.assertEqual(row["family_low"], "")
        self.assertEqual(row["legacy_regression"], "True")

    def test_uninformative_trials_remain_visible(self):
        data = comparison([90], repeat=3, gated=False)
        data["pair_unit"] = "block"
        row = self.screen(data)[0]
        self.assertEqual(row["legacy_regression"], "")
        self.assertEqual(row["family_high"], "")
        self.assertEqual(row["drop_one_low"], "")
        self.assertEqual(row["status"], "unresolved")
        self.assertEqual(
            set(row["reasons"].split("|")),
            {"ungated", "shared_process", "few_calls", "insufficient_pairs"},
        )

    def test_few_calls_cannot_be_rescued_by_many_pairs(self):
        row = self.screen(comparison([90] * 14, repeat=19))[1]
        self.assertEqual(row["family_high"], "0.9")
        self.assertEqual(row["reasons"], "few_calls")
        self.assertEqual(row["status"], "unresolved")

    def test_overlap_with_limit_stays_unresolved_even_if_gate_does_not_reject(self):
        row = self.screen(comparison([90, 110] * 5))[0]
        self.assertEqual(row["status"], "unresolved")
        self.assertIn("interval_crosses_limit", row["reasons"])
        self.assertEqual(row["legacy_regression"], "False")

    def test_controls_flag_both_directions_and_never_support_a_candidate(self):
        trial = self.save(comparison([100] * 10))
        for ns in (90, 110):
            path = self.save(comparison([ns] * 10, control=True), "control")
            rows = self.run_cli("--margin", "0.05", trial, "--aa", path)
            self.assertEqual(rows[0]["status"], "within")
            self.assertEqual(rows[4]["status"], "control")
            self.assertIn("control_shift", rows[4]["reasons"])
            self.assertEqual(
                self.run_cli("--margin", "0.05", path)[0]["status"], "control"
            )

    def test_check_keeps_all_rows_and_distinguishes_inconclusive_results(self):
        opts = ("--margin", "0.05")
        fast = self.save(comparison([97] * 12), "fast")
        slow = self.save(comparison([112] * 12), "slow")
        uncertain = self.save(comparison([100] * 12, gated=False), "uncertain")
        control = self.save(comparison([100] * 12, control=True), "control")
        drift = self.save(comparison([93] * 12, control=True), "drift")
        for expected, paths in (
            (0, [fast]),
            (0, [fast, "--aa", control]),
            (1, [fast, slow]),
            (1, [slow, uncertain]),
            (3, [fast, uncertain]),
            (3, [fast, "--aa", drift]),
            (3, [slow, drift]),
            (3, [control]),
        ):
            with self.subTest(paths=paths):
                original = self.run_cli(*opts, *paths)
                self.assertEqual(self.code, 0)
                checked = self.run_cli(*opts, "--check", *paths)
                self.assertEqual(self.code, expected)
                self.assertEqual(checked, original)

    def test_control_needs_same_full_digest_build_and_modes(self):
        self.reject("--margin", "0.05", "--aa", self.save(report()))
        for field, value in (
            ("reference_sha256", "b" * 63 + "a"),
            ("reference_engine", "graph"),
            ("reference_inference", "graph"),
            ("reference_build", {"checked_gradients": False}),
            ("reference_build", {"checked_gradients": 1}),
        ):
            data = comparison([100] * 10, control=True)
            trial = next(iter(data["results"].values()))
            (data if field in data else trial)[field] = value
            self.reject("--margin", "0.05", "--aa", self.save(data))

    def test_validate_every_report_and_the_margin_before_writing(self):
        path = self.save(comparison([90] * 10))
        self.reject(path)
        self.reject("--margin", "0.05")
        self.reject("--margin", "0.05", path, path)
        for margin in ("nan", "inf", "-0.01"):
            self.reject("--margin", margin, path)
        data = comparison([90] * 10)
        trial = next(iter(data["results"].values()))
        trial["infer"]["paired"]["p95"]["family_interval"] = (1, 1)
        self.reject("--margin", "0.05", path, self.save(data, "broken"))


if __name__ == "__main__":
    unittest.main()
