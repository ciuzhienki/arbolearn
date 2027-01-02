"""Offline checks with tiny exact permutations and a synthetic worker fixture."""

import argparse
import json
import math
import subprocess
import unittest
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import comparisons
import evidence
import observe
import panel
import review

WORKER = None


class Siblings(unittest.TestCase):
    def test_restriction_and_tournament_marginals(self):
        ids = range(5)
        for n in (1, 2, 3, 4):
            subset = set(range(1, n + 1))
            counts = Counter(
                tuple(a for a in order if a in subset) for order in permutations(ids)
            )
            self.assertEqual(len(counts), math.factorial(n))
            self.assertEqual(set(counts.values()), {120 // math.factorial(n)})
            pairs = Counter()
            for order, count in counts.items():
                pairs[order[:2]] += count
            self.assertEqual(len(pairs), n * max(1, n - 1))
            self.assertEqual(len(set(pairs.values())), 1)

    def test_shared_errors_can_reverse_a_useful_override(self):
        def override(x, y):
            a, b = 1 + x, y
            scale = math.sqrt(4 / (a * a + b * b))
            return scale * (a - b) > math.log(2.0)

        words = (-10, 10)
        self.assertEqual(sum(override(z, z) for z in words), 0)
        self.assertEqual(sum(override(x, y) for x, y in product(words, repeat=2)), 1)

    def test_small_dispatch_and_box_cases(self):
        self.assertEqual(
            evidence.child_jobs(77, 0, evidence.BOX.Stream(55 ^ 4)), (-10505, 11)
        )
        self.assertEqual(evidence.child_boxes(77, 5, evidence.BOX.Stream(55)), (9, 15))
        self.assertEqual(
            evidence.child_game(
                (0xFEFCA8F0E9E22400, 0x0000540C141C1B7F), 25, evidence.BOX.Stream(55)
            ),
            (1, 14),
        )

    def test_first_phase_scale_and_forced_pass(self):
        self.assertEqual(evidence.scale(dict.fromkeys(range(16), 3), 3), 1e8)
        self.assertAlmostEqual(
            evidence.scale(dict.fromkeys(range(16), 1), 3), math.sqrt(0.5)
        )
        # On game seed 16 the first placement at square 56 forces the next player to pass.
        state = (4484516984863588366, 13890168395279416832)
        after = evidence.moves(*state)[56]
        self.assertFalse(evidence.moves(*after))
        self.assertEqual(len(evidence.moves(*reversed(after))), 8)
        if WORKER is None:
            return
        # Misclassifying this grandchild as another first child would duplicate its trace.
        result = subprocess.run(
            [WORKER],
            input=b"unit G 0 16 32 55\n1 0 128 BIM16\nend\n",
            check=True,
            stdout=subprocess.PIPE,
        )
        row = result.stdout.splitlines()[1].decode().split("\t")
        self.assertIn(56, observe.observed(row[14])[1])

    def test_multiplicity_and_early_stop(self):
        self.assertAlmostEqual(comparisons.upper(0, 256), 1 - (0.05 / 18) ** (1 / 256))
        self.assertLess(comparisons.upper(3, 256), 0.05)
        self.assertGreater(comparisons.upper(4, 256), 0.05)
        self.assertEqual(comparisons.upper(256, 256), 1.0)
        self.assertAlmostEqual(panel.t_limit(255, 18), 3.0207538397)
        out = {"screen": []}

        def pairing(amount):
            return comparisons.Pair(amount, amount, 0.01, set(), True, True)

        dev = {"D": {"SM16": (pairing(-0.01),), "BIM16": (pairing(0.01),)}}
        valid = {"D": {"SM16": (pairing(0.02), True), "BIM16": (pairing(0.02), False)}}
        self.assertFalse(
            any(comparisons.qualify(out, {"dev": dev, "validation": valid}).values())
        )

    def test_missing_archive_and_wrong_salt(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(ValueError):
                review.inventory(folder, ["dev"])
            key = folder / "bad.json"
            key.write_text(json.dumps({"dev": "00" * 16}))
            with self.assertRaises(ValueError):
                dict(panel.plans(key))
        with self.assertRaises(ValueError):
            observe.observed("0:0,5:2:1,5:4:1")

    def test_full_fixture_when_requested(self):
        if WORKER is None:
            self.assertEqual(
                sum(
                    len(list(panel.Unit(t, 0, 77, 32, 55, b"fixture", 0).jobs()))
                    for t in panel.TASKS
                ),
                832,
            )
            return
        batch = [panel.Unit(t, 0, 77, 32, 55, b"fixture", 0) for t in panel.TASKS]
        result = subprocess.run(
            [WORKER], input=panel.script(batch), check=True, stdout=subprocess.PIPE
        )
        data = result.stdout
        try:
            records, stable = observe.parse(batch, data, set())
            self.assertEqual(len(records), 3)
            rows = data.splitlines()
            line = next(i for i, x in enumerate(rows) if b"\tIM16\t" in x)
            for field in (5, 7, 14, 15):
                edited = rows[line].split(b"\t")
                edited[field] = b"1" if field != 14 else b"0:0"
                fake = rows.copy()
                fake[line] = b"\t".join(edited)
                raw = b"\n".join(fake) + b"\n"
                if field == 15:
                    self.assertEqual(observe.parse(batch, raw, set())[1], stable)
                else:
                    with self.assertRaises(ValueError):
                        observe.parse(batch, raw, set())
            with self.assertRaises(ValueError):
                observe.parse(batch, data.split(b"\n", 1)[1], set())
        finally:
            panel.decode.panels.close()
            panel.decode.boxes.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path)
    WORKER = cli.parse_args().worker
    unittest.main(argv=["test_siblings"])
