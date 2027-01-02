"""Small controls for case construction, timing order, and acceptance."""

import math
import tempfile
import unittest
from pathlib import Path

from panels import HERE, cells, combinations, load, roots
from results import decision, intervals, parse, tree_bytes
from review import verify


def synthetic(order=781):
    p = (4, 32, 1, 817, "T16", order)
    fields = [
        "cell",
        "p",
        *p,
        2,
        4224,
        1,
        2,
        3,
        4,
        5,
        6,
        "89afbfc4ac5dd360",
        "0" * 16,
        "a" * 16,
    ]
    lines = [" ".join(map(str, fields))]
    for g in range(17):
        for r in range(2):
            for k in range(2):
                arm = "AB"[((order >> g) & 1) ^ r ^ k]
                duration = 99 if not g else {"A": 20, "B": 15}[arm]
                lines.append(f"clock p {g} {r} {k} {arm} {duration}")
    return ("\n".join(lines) + "\n").encode(), {"p": p}


def evidence(fault):
    for arm in ("aa", "ab"):
        for w, b, n, mode in combinations(arm):
            fast = int(arm == "ab" and mode.startswith("T"))
            upper = 0.86 if fast else 1.01
            flag = int(arm == "aa" and fault == "control")
            if mode == "P16" and fault == "fallback":
                upper = 1.05
            net = 0.95 if fault == "net" and w == 4 else upper
            if fault == "separate" and w == 32 and (n == 1) == (b == 128):
                fast = 0
            yield arm, w, b, n, mode, 1.0, 1.0, 1.0, 0.85, upper, net, fast, 0, flag


class TestTracking(unittest.TestCase):
    def test_orders_and_warmup(self):
        raw, keys = synthetic()
        r = parse(raw, keys)["p"]
        self.assertEqual(intervals([r, r]), (0.75,) * 5)
        cases = (
            raw[:-12],
            raw + b"extra\n",
            raw.replace(b" 4224 ", b" 42 "),
            raw.replace(b" A 20", b" A 0", 1),
            raw.replace(b" A 20", b" B 20", 1),
            raw.replace(b"89af", b"0000"),
        )
        for v in cases:
            with self.assertRaises(ValueError):
                parse(v, keys)

    def test_controls_can_block_an_improvement(self):
        self.assertEqual(decision(list(evidence(None)))[-1], 1)
        for flag in ("net", "control", "fallback", "separate"):
            self.assertEqual(decision(list(evidence(flag)))[-1], 0)
        self.assertLess(96 * sum(math.comb(32, i) for i in range(7)) / 2**32, 0.026)

    def test_roots_and_identity(self):
        self.assertEqual(tree_bytes(4, 128, 64, "F16"), 693504)
        self.assertEqual(roots(32, 64, 1974), "c09ba798890dd51c")
        keys = load(HERE / "reveals.json")
        tests, controls = cells(keys, "ab"), cells(keys, "aa")
        self.assertEqual((len(tests), len(controls)), (60, 36))
        self.assertEqual(len({v[3] for v in tests.values()}), 4)
        for key, row in controls.items():
            self.assertEqual(tests[key][:-1], row[:-1])
        with self.assertRaises(ValueError):
            cells(dict.fromkeys("ab", keys["a"]), "ab")

    def test_no_records(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            verify(Path(folder))


if __name__ == "__main__":
    unittest.main()
