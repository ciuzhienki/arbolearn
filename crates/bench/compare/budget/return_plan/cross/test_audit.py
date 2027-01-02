"""Check the crossover accounting and reject damaged or ambiguous evidence."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from audit import (
    ARMS,
    FIELDS,
    FIXED,
    WEIGHTS,
    N,
    decode,
    effects,
    encode,
    load,
    summarize,
)


def sample():
    return {
        "trust": 2.4,
        "draws": 128,
        "roots": 1,
        "paths": 64,
        "transitions": 8192,
        "pilot_rows": 128,
        "a_rows": 128,
        "m_rows": 128,
        "visited_a": 8,
        "visited_m": 8,
        "error_a": 0,
        "error_m": 1e-12,
        **{k: int(k == "s2") for k in WEIGHTS},
        **{a: 1.0 for a in ARMS},
        **{"p" + a: "000000000" for a in ARMS},
    }


class Audit(unittest.TestCase):
    def test_the_two_orders_and_play_rule_can_reverse_signs(self):
        x = {"PA": 3, "PM": 1, "AA": 2, "AM": 7, "MA": 9, "MM": 3, "DA": 1, "DM": 3}
        got = effects(x)
        self.assertEqual((got["fixed_a"], got["fixed_m"]), (5, -6))
        self.assertEqual((got["alloc_a"], got["alloc_m"]), (7, -4))
        self.assertEqual((got["direct"], got["allocation"]), (-0.5, 1.5))
        self.assertEqual((got["play"], got["played"], got["full"]), (-3, -2, 2))
        self.assertEqual((got["interaction"], got["abs_gap"]), (-11, -1))

    def test_magnitudes_precede_averaging_and_ties_are_strict(self):
        # Toggling payments changes two values equally, independently of allocation.
        rows = [
            sample() | {"PM": 1 + d, "AM": 1 + d, "MM": 1 + d}
            for d in (1, -1, 1e-10, -1e-10) * (N // 4)
        ]
        result = {"panels": [], "effects": [], "opposite": []}
        summarize("Contracts", 400, rows, result)
        values = {r["effect"]: r for r in result["effects"]}
        self.assertAlmostEqual(values["direct"]["mean"], 0)
        self.assertAlmostEqual(values["abs_direct"]["mean"], 0.5)
        self.assertEqual(values["abs_gap"]["se"], values["abs_direct"]["se"])
        self.assertEqual(values["direct"]["gains"], N // 4)
        self.assertEqual(values["direct"]["losses"], N // 4)
        self.assertEqual(values["direct"]["min_seed"], 401)

    def test_policy_references_are_local_and_lossless(self):
        raw = sample() | {"PM": 2, "pPM": "300000000", "DA": 2, "pDA": "300000000"}
        row = decode("Contracts", 8, raw, compact=False)
        encoded = encode(row)
        self.assertEqual((encoded["pAA"], encoded["pDA"]), ("PA", "PM"))
        saved = encoded | {k: row[k] for k in FIXED}
        self.assertEqual(row, decode("Contracts", 8, saved, compact=True))
        for change in ({"pPA": "MM"}, {"pDA": "PA"}):
            with self.assertRaises(ValueError):
                decode("Contracts", 8, saved | change, compact=True)

    def test_incomplete_replays_or_invalid_inputs(self):
        for field, value in [
            ("s1", 0.5),
            ("s2", -1),
            ("pilot_rows", 96),
            ("visited_m", 7),
            ("m_rows", 129),
            ("roots", 2),
            ("transitions", 0),
            ("AA", 2),
            ("pMA", "000000010"),
            ("error_a", 1.1e-9),
            ("error_m", float("nan")),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                decode("Contracts", 8, sample() | {field: value}, compact=False)

    def test_log_coverage_and_duplicate_detection(self):
        header = "cross,task,seed," + ",".join(FIELDS) + "\n"
        row = "cross,Contracts,3," + ",".join(str(sample()[k]) for k in FIELDS) + "\n"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "raw.log"
            for text in (header + row, row, header + row + row):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load(path, 3)


if __name__ == "__main__":
    unittest.main()
