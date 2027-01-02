"""Synthetic panel checks. No benchmark processes or GPU are required."""

import copy
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

os.environ["JAX_PLATFORMS"] = "cpu"

import review
from review import JAX, KEYS, RUNNERS, SOLO, digest, live, orders, summarize


def fixture(arms=("alias", "published", "jax4")):
    score = dict(start=1.0, mean=0.5, q_rmse=0.2)
    snapshots = ("online", "target", "next_online")
    design = dict(
        task="lake",
        arms=list(arms),
        repeats=2,
        anchor=digest(b"anchor"),
        inputs=digest(b"inputs"),
        rust_policy={k: score for k in snapshots},
        jax=dict(
            script_sha256=SOLO,
            controls_sha256=digest(b"controls"),
            affinity=[0],
            jax="test",
            numpy="test",
            gpu="test",
        ),
    )
    trials = []
    for order in orders(arms, 2, known=RUNNERS):
        trial = {}
        for arm in order:
            row = trial[arm] = dict(
                ok=True,
                code=0,
                elapsed_ns=1000,
                maxrss_kib=2048,
                warmup=[12] * 8,
                timed=[10] * 64,
            )
            if arm == "published":
                row["adopt_ns"] = 100
            if arm not in JAX:
                continue
            fields = {
                k: dict(first=None, different=0, max_abs=0.0) for k in ("losses", *KEYS)
            }
            row.update(
                source_sha256=JAX[arm],
                trajectory=digest(b"weights"),
                allocator_peak_bytes=None,
                peak_loss=0,
                peak_weight=0,
                checks={
                    name: dict(close=True, fields=copy.deepcopy(fields))
                    for name in ("gradient", "live")
                },
                policy={
                    k: dict(
                        states=1, changed_states=[], max_abs_q=0, rust=score, jax=score
                    )
                    for k in snapshots
                },
            )
        trials.append(trial)
    return dict(design=design, trials=trials)


def fail(row):
    row.update(code=1, ok=False)
    result = row["checks"]["gradient"]
    result["close"] = False
    first = dict(
        index=2, step=3, actual=1, reference=0, abs_difference=1, tolerance=live.ATOL
    )
    result["fields"]["losses"].update(different=1, max_abs=1, first=first)


class Panels(unittest.TestCase):
    def test_full_panel(self):
        result = summarize(fixture())
        self.assertTrue(result["ok"])
        self.assertEqual(result["pairs"], 12)
        self.assertEqual(len(result["ratios"]), 3)
        self.assertEqual(result["arms"]["published"]["adopt_ns"]["median"], 100)
        self.assertIsNone(result["device_peak_mib"])

    def test_one_failed_fit_excludes_its_entire_arm(self):
        panel = fixture(("jax4", "vjp", "naive"))
        fail(panel["trials"][4]["vjp"])
        result = summarize(panel)
        self.assertFalse(result["ok"])
        self.assertEqual(list(result["ratios"]), ["naive/jax4"])
        vjp = result["arms"]["vjp"]
        self.assertEqual(vjp["passed"], 11)
        self.assertEqual(vjp["mismatches"][5]["gradient"]["losses"]["step"], 3)
        self.assertNotIn("updates_s", vjp)
        self.assertNotIn("p50_ms", vjp)
        self.assertEqual(len(panel["trials"][4]["vjp"]["timed"]), 64)

    def test_short_pilot_has_no_ratios(self):
        panel = fixture(("jax4", "vjp"))
        self.assertEqual(summarize(panel)["ratios"], {})

    def test_failed_save_and_summary_retain_all_trials(self):
        panel = fixture()
        fail(panel["trials"][3]["jax4"])
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            archive = Path(folder) / "panel.json"
            args = ["review", "save", "raw", "anchor", str(archive)]
            args.extend([*panel["design"]["arms"], "--program", "cpu"])
            with patch.object(review, "read", return_value=panel), patch.object(
                sys, "argv", args
            ):
                self.assertEqual(review.main(), 1)
            self.assertEqual(review.rows(archive), [panel])
            with patch.object(sys, "argv", ["review", "summary", str(archive)]):
                self.assertEqual(review.main(), 1)

    def test_bad_evidence(self):
        for arm, field, value in (
            ("published", "adopt_ns", True),
            ("published", "adopt_ns", -1),
            ("published", "adopt_ns", 900),
            ("alias", "adopt_ns", 1),
            ("alias", "timed", [1] * 63),
            ("jax4", "source_sha256", JAX["vjp"]),
            ("jax4", "policy", {}),
            ("jax4", "allocator_peak_bytes", -1),
            ("jax4", "peak_loss", 1.0),
            ("jax4", "code", 1),
        ):
            with self.subTest(field=field, value=value):
                panel = fixture()
                panel["trials"][0][arm][field] = value
                with self.assertRaises(ValueError):
                    summarize(panel)

    def test_stale_failure_or_mislabelled_exit(self):
        panel = fixture()
        row = panel["trials"][1]["jax4"]
        fail(row)
        row["ok"] = True
        with self.assertRaises(ValueError):
            summarize(panel)
        row["ok"] = False
        row["checks"]["gradient"]["fields"]["losses"]["first"]["step"] = 2
        with self.assertRaises(ValueError):
            summarize(panel)

    def test_missing_or_reordered_process(self):
        panel = fixture()
        trial = panel["trials"].pop()
        with self.assertRaises(ValueError):
            summarize(panel)
        panel["trials"].append(dict(reversed(trial.items())))
        with self.assertRaises(ValueError):
            summarize(panel)

    def test_historical_defaults_reject_both_drift_and_other_sources(self):
        import control_jax as oracle

        case = live.design("lake")
        rates = live.rates(case, None)
        schedule = live.schedule(oracle, case, rates)
        ref = dict(
            initial=[0.0],
            rates=rates,
            next_step=case["next_step"],
            losses=[[0.0, 0.0]] * case["next_step"],
        )
        ref.update({k: [[0.0], [0.0]] for k in KEYS})
        data = dict(
            case=case,
            trials=[{}],
            unroll=4,
            xla_mode="default",
            input_sha256="inputs",
            rust_sha256="anchor",
            controls_sha256=digest(schedule.tobytes()),
            source_sha256=JAX["jax4"],
            script_sha256=SOLO,
            affinity=[0],
            gpu="test",
            numpy="test",
            jax="test",
            atol=live.ATOL,
            rtol=live.RTOL,
            losses=[0.0] * case["next_step"],
        )
        data.update({k: [0.0] for k in KEYS})
        data["checks"] = live.compare(ref, data)
        args = (data, "anchor", ref, case, "inputs")
        self.assertEqual(review.check_jax(*args)["peak_loss"], 0)
        data["losses"][0] = 1
        data["checks"] = live.compare(ref, data)
        with self.assertRaisesRegex(ValueError, "trajectory diverged"):
            review.check_jax(*args)
        data["source_sha256"] = JAX["vjp"]
        with self.assertRaisesRegex(ValueError, "different JAX worker"):
            review.check_jax(*args, require_close=False)
        opts = dict(source=JAX["vjp"], require_close=False)
        self.assertEqual(review.check_jax(*args, **opts)["peak_loss"], 1)
        data["losses"][0] = 0
        with self.assertRaisesRegex(ValueError, "stale comparisons"):
            review.check_jax(*args, **opts)


if __name__ == "__main__":
    unittest.main()
