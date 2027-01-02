"""Test f32 comparisons, replay identity, and counting each case once."""

import lzma
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from training.quality.repeat import review


class Repeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = lzma.decompress(review.ARCHIVE.read_bytes())
        cls.primary = lzma.decompress(review.replay.ARCHIVE.read_bytes())
        cls.cases = review.restore(cls.raw, cls.primary)

    def test_prefixes_use_both_fits_and_only_shared_steps(self):
        case = {
            896: {"rust": {"losses": [-0.0, 2.0]}},
            1024: {"rust": {"losses": [-0.0, 2.0, 3.0]}},
            "original": {"rust": {"losses": [0.0, 1.0, 5.0]}},
        }
        old, new = review.prefixes(case, "rust", 896)
        self.assertEqual((old["first_step"], old["first_outside"]), (1, 2))
        self.assertEqual((new["first_step"], new["outside"]), (None, 0))

    def test_verify_digests_can_differ_without_a_loss_difference(self):
        row = {
            "rust": {
                "losses": [1],
                "values": [[0.0, 1.0]],
                "weights": {"online": "a", "target": "b"},
            },
            "actions": {"rust": {36: 0}},
            "goals": {"rust": False},
        }
        other = deepcopy(row)
        other["rust"]["weights"]["target"] = "c"
        other["rust"]["values"][0][0] = -0.0
        result = review.repeat({"original": row, 1024: other}, "rust")
        self.assertIsNone(result["loss"]["first_step"])
        self.assertEqual(result["q"], 1)
        self.assertTrue(result["target"])
        self.assertFalse(result["online"] or result["actions"] or result["goal"])

    def test_switches_count_once_and_cover_unvisited_states(self):
        actions = {36: 0, 35: 2, 1: 0, **dict.fromkeys(range(24, 35), 1)}

        def row(changes):
            policy = actions | changes
            reached, _ = review.replay.cliff(policy)
            return {"goals": {"rust": reached}, "actions": {"rust": policy}}

        case = {896: row({}), 960: row({36: 1}), 1024: row({})}
        self.assertEqual(review.path(case[960], "rust")[0], "fall")
        self.assertEqual(list(review.outcomes([case], "rust")), [1, 0, 1, 1, 1, 1, 1])
        case[960] = row({1: 1})
        self.assertEqual(list(review.outcomes([case], "rust")), [1, 1, 1, 0, 0, 0, 1])

    def test_margins_distinguish_ties_from_an_unavoidable_change(self):
        # Force the shortest safe route once the policy leaves the start.
        from training.quality.repeat.routes import distances

        rows = {s: {1: 1.0} for s in range(24, 35)}
        rows[35] = {2: 1.0}
        rows[36] = {3: 1.0, 0: 1.0}
        self.assertEqual(distances(rows), (1, 0.0))
        rows[36] = {0: 1.0, 3: 1.0}
        self.assertEqual(distances(rows), (0, 0.0))
        rows[36] = {3: 1.0, 0: -1.0}
        rows[24] = {2: 0.5, 1: -0.5}
        count, factor = distances(rows)
        self.assertEqual(count, 2)
        # Only the larger of the two gaps sets the required factor.
        self.assertAlmostEqual(factor, 1 / (review.replay.RTOL + review.replay.ATOL))

    def test_cliff_paths_keep_the_countdown_phase(self):
        successes = [
            ("dqn", 8502),
            ("dqn", 8503),
            ("dqn", 8506),
            ("double", 8502),
            ("double", 8506),
        ]
        lost = {}
        shorter = []
        for key, case in self.cases.items():
            d = review.diagnose(case[1024], "rust")
            if d["fixed"][2].goal and not d["fixed"][4].goal:
                lost[key] = d
            if d["fixed"][2].goal and not d["blocks"][2].goal:
                shorter.append(key)
        self.assertCountEqual(shorter, [("double", 8505), ("double", 8506)])
        self.assertCountEqual(lost, successes)
        self.assertTrue(all(d["blocks"][4].goal for d in lost.values()))
        self.assertEqual(
            {k for k, d in lost.items() if d["tied_route"]},
            {("dqn", 8502), ("dqn", 8503)},
        )
        stalled = lost["dqn", 8506]
        self.assertEqual(stalled["fixed"][4].states, [36, 24, 24])
        self.assertEqual(stalled["blocks"][4].states, [36, *range(24, 36), 47])
        self.assertEqual(lost["dqn", 8502]["blocks"][4].states[:3], [36, 36, 24])
        # The countdown can also destroy a successful fixed-depth policy.
        reverse = review.diagnose(self.cases["double", 8505][960], "rust")
        self.assertTrue(reverse["fixed"][4].goal)
        self.assertFalse(reverse["blocks"][4].goal)
        self.assertEqual(reverse["blocks"][4].states, [36, 24, 25, 13, 12, 0, 1, 0, 12])

    def test_route_bounds_cover_all_archived_failures(self):
        failures = []
        for case in self.cases.values():
            for row in case.values():
                for worker in review.WORKERS:
                    d = review.diagnose(row, worker)
                    if d["fixed"][0].goal:
                        self.assertEqual((d["changes"], d["factor"]), (0, 0))
                    else:
                        failures.append(d)
                        self.assertGreater(d["factor"], 1.0)
        self.assertEqual(len(failures), 111)
        rows = review.verification_rows(self.cases, self.primary)
        headers = [r for r in rows if isinstance(r[0], str)]
        self.assertEqual(len(headers), 216)
        self.assertEqual(
            {row[:5] for row in headers},
            {
                (task, worker, fit, method, seed)
                for task in ("cliff", "inventory", "lake")
                for worker in review.WORKERS
                for fit in (
                    ("original", *review.ORDER) if task == "cliff" else ("original",)
                )
                for method in review.METHODS
                for seed in range(8501, 8507)
            },
        )
        self.assertEqual(sum(r[0] == "cliff" for r in headers), 144)

    def test_archive(self):
        self.assertEqual(len(self.cases), 12)
        doc = (review.HERE / "README.md").read_text()
        self.assertIn(review.sha(self.raw), doc)
        self.assertIn(review.sha(self.primary), doc)
        output = "\n".join(review.tables(self.cases))
        self.assertEqual(review.render_readme(doc, output), doc)
        sample = self.cases["dqn", 8501]
        old = sample["original"]
        for n in review.ORDER:
            self.assertIn(n, sample)
            wrong = sample[n] | {"prefix": "0" * 64}
            with self.assertRaisesRegex(ValueError, "replay"):
                review.check_input(wrong, old, n)
        with self.assertRaisesRegex(ValueError, "trial"):
            review.check_input(sample[896], old, 960)

    def test_render_restores_misplaced_tables_without_moving_prose(self):
        doc = (review.HERE / "README.md").read_text()
        output = "\n".join(review.tables(self.cases))
        _, gaps, prefixes, counts, paths, *_ = output.split("\n\n")
        # The old membership check accepted the path table in the second position.
        rotation = {gaps: paths, prefixes: gaps, counts: prefixes, paths: counts}
        misplaced = "\n\n".join(rotation.get(b, b) for b in doc.split("\n\n"))
        self.assertNotEqual(misplaced, doc)
        self.assertEqual(review.render_readme(misplaced, output), doc)
        for wrong in (doc.replace(paths, ""), doc + "\n\n" + paths):
            with self.assertRaisesRegex(ValueError, "missing or extra"):
                review.render_readme(wrong, output)

    def test_initial_predictions_and_target_refresh(self):
        for case in self.cases.values():
            initial = review.flat(case["original"]["initial"])
            for n in review.ORDER:
                self.assertIsNone(
                    review.first_step(initial, review.flat(case[n]["initial"]))
                )
            for w in review.WORKERS:
                weights = case[896][w]["weights"]
                self.assertEqual(weights["online"], weights["target"])

    def test_retained_failures(self):
        for worker, seed in (("jax", 8503), ("controls", 8502)):
            witness = review.witness(self.cases["double", seed])[worker]
            self.assertEqual(witness["paths"]["original"][0], "15")
            self.assertEqual(witness["paths"][1024][0], "loop")
        aligned = {
            w: [
                k
                for k, case in self.cases.items()
                if all(
                    review.prefixes(case, w, n)[1]["first_step"] is None
                    for n in review.EARLY
                )
            ]
            for w in review.WORKERS
        }
        self.assertEqual(len(aligned["rust"]), 12)
        self.assertEqual(aligned["jax"], [])
        self.assertEqual(aligned["controls"], [("dqn", 8506)])
        case = self.cases["double", 8505]
        self.assertEqual(
            [review.path(case[n], "rust")[0] for n in review.ORDER],
            ["13", "loop", "15"],
        )


if __name__ == "__main__":
    unittest.main()
