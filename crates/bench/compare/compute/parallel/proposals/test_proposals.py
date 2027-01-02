"""Independent, deterministic checks with no imports from the race."""

import csv
import hashlib
import unittest
from itertools import combinations, product
from math import exp, fsum, prod, sqrt
from pathlib import Path

from compare import batch
from fixed import CASES, METHODS, RATES, SIZES, continuous, limits, packet
from policy import serve

HERE = Path(__file__).resolve().parent


def atoms(labels, case):
    laws = []
    for label in labels:
        q = case.q1 if label else case.q0
        if case.constant and label:
            laws.append([(q, 1)])
        else:
            laws.append([(0, 1 - q), (1, q)])
    for outcomes in product(*laws):
        yield tuple(x for x, _ in outcomes), prod(p for _, p in outcomes)


def enumerate_ordered(case, rate, b, rule):
    """Replay actual proposals, independent labels, and all return streams."""
    pieces = []
    split = rule == "Split"
    repetition = 2 if rule == "Twins" else 1
    tapes = (
        [(0,) * (b // 2) + (1,) * (b // 2)]
        if split
        else product((0, 1), repeat=b // repetition)
    )
    for tape in tapes:
        label_prob = 1 if split else prod(case.p if i else 1 - case.p for i in tape)
        labels = tuple(i for i in tape for _ in range(repetition))
        for returns, chance in atoms(labels, case):
            if split:
                a = exp(rate * sum(returns[: b // 2]) * 2 / b) * (1 - case.p)
                h = exp(rate * sum(returns[b // 2 :]) * 2 / b) * case.p
                x = h / (h + a)
            else:
                calls = []
                draw = iter(tape)

                def run(rows, calls=calls, returns=returns):
                    calls.append(rows)
                    return returns

                policy = serve(rule, rate, b, draw.__next__, run)
                assert next(draw, None) is None and calls == [labels]
                assert (
                    abs(sum(policy.values()) - 1) < 1e-12 and min(policy.values()) >= 0
                )
                x = policy.get(1, 0)
            pieces.append((label_prob * chance, x))
    return pieces


class Checks(unittest.TestCase):
    def test_ordered_packets(self):
        for c, b, m in product(CASES, (2, 4), METHODS):
            target = c.target(8)
            rows = enumerate_ordered(c, 8, b, m)
            expected = packet(c, 8, b, m)
            self.assertAlmostEqual(fsum(w for w, x in rows), 1)
            for key, f in (
                ("second", lambda x: x),
                ("moment2", lambda x: x * x),
                ("mean_packet_TV", lambda x, t=target: abs(x - t)),
                ("RMSE", lambda x, t=target: (x - t) ** 2),
            ):
                value = fsum(w * f(x) for w, x in rows)
                self.assertAlmostEqual(
                    expected[key], sqrt(value) if key == "RMSE" else value, places=12
                )

    def test_pairwise_weights(self):
        labels = ("x", "y", "x", "z")
        rs = (1, 0.25, 0, 0.75)
        expected = {k: 0 for k in labels}
        for i, j in combinations(range(4), 2):
            w = (1 + rs[i] - rs[j]) / 2
            expected[labels[i]] += w / 6
            expected[labels[j]] += (1 - w) / 6
        result = serve("Pair", 8, 4, iter(labels).__next__, lambda _: rs)
        for k, v in expected.items():
            self.assertAlmostEqual(result[k], v, places=14)

    def test_continuous_limit(self):
        labels = (0.2, 0.9, 0.4, 0.6)
        z = (0, 1, 1, 0)
        a, b = (
            serve(rule, 8, 4, iter(labels).__next__, lambda _: z)
            for rule in ("Group", "Rows")
        )
        self.assertEqual(a, b)
        for rate, n in product(RATES, SIZES):
            row = continuous(rate, n)
            self.assertTrue(0.5 <= row["Group"] <= 2 / 3)
            self.assertTrue(0.5 - 1e-10 <= row["Twins"] <= 3 / 4 + 1e-10)
            self.assertEqual(row["Pair"], 7 / 12 if n else 0.5)
            if n == 2:
                self.assertAlmostEqual(row["Twins"], 0.5, places=10)
                self.assertAlmostEqual(
                    row["Rows"], 1 / 4 + (2 * exp(rate) + 1) / (6 * (exp(rate) + 1))
                )

    def test_hidden_bands(self):
        for rate in RATES:
            law = limits(rate)
            self.assertAlmostEqual(law["band_target"], CASES[3].target(rate))
            self.assertLess(law["band_Group"], 0.5)
            self.assertEqual(law["band_Twins"] < 0.5, rate > 2)
            self.assertLess(law["uniform_Group"], 2 / 3)
            self.assertLess(law["uniform_Twins"], 3 / 4)
            for k, rule in [(1, "Group"), (2, "Twins")]:
                # Sum ordered rewards on each half. Normalize the limiting expectations.
                e = [
                    fsum(
                        w * exp(rate * sum(rs) / k)
                        for rs, w in atoms((j,) * k, CASES[3])
                    )
                    for j in (0, 1)
                ]
                self.assertAlmostEqual(e[1] / sum(e), law["band_" + rule])

    def test_no_rows(self):
        for c, rate in product(CASES, RATES):
            point = packet(c, rate, 0, "Group")
            exact = packet(c, rate, 0, "Group", supplied=True)
            self.assertAlmostEqual(point["moment2"], c.p)
            self.assertAlmostEqual(exact["sd"], 0)
            self.assertAlmostEqual(exact["RMSE"], abs(c.p - c.target(rate)))
            ref = batch(c, rate, 0)
            self.assertAlmostEqual(ref["RMSE"], point["RMSE"])
            # A zero-length attempt is still a random label in Batch.
            self.assertAlmostEqual(
                ref["supplied"] ** 2, exact["RMSE"] ** 2 + exp(-rate) * c.p * (1 - c.p)
            )
        self.assertEqual(serve("Pair", 8, 0, lambda: "new", None), {"new": 1.0})

    def test_counterexamples(self):
        tied = CASES[-1]
        self.assertLess(packet(tied, 8, 8, "Group")["second"], 0.5)
        rare = CASES[1]
        result = packet(rare, 16, 32, "Group")
        self.assertAlmostEqual(result["miss_second"], (63 / 64) ** 32)
        self.assertGreater(result["RMSE_floor"], 0.76)
        self.assertGreater(result["RMSE"], result["RMSE_floor"])

    def test_service_guards(self):
        for n in (-1, 3):
            with self.assertRaises(ValueError):
                serve("Group", 2, n, None, None)
        with self.assertRaises(ValueError):
            serve("Split", 2, 2, None, None)
        for bad in ([0], [-1, 0], [0, float("nan")]):
            with self.assertRaises(ValueError):
                serve("Rows", 2, 2, lambda: "x", lambda _, bad=bad: bad)

    def test_table(self):
        digest = hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
        self.assertEqual(
            digest, "4a8d59bd625cb68c8fef2202c2842b13076a12e09d53dcedecf997f84c2ce9e7"
        )
        data = list(
            csv.DictReader(
                (HERE / "group.tsv").read_text().splitlines(), delimiter="\t"
            )
        )
        grid = list(product(CASES, RATES, SIZES))
        self.assertEqual(len(data), len(grid))
        for row, (c, rate, n) in zip(data, grid, strict=True):
            self.assertEqual(
                (row["case"], int(row["rate"]), int(row["B"])), (c.name, rate, n)
            )
            self.assertAlmostEqual(float(row["target"]), c.target(rate), places=10)
            for metric in ("TV", "RMSE"):
                self.assertGreaterEqual(
                    float(row[metric]) + 1e-10, float(row[metric + "_floor"])
                )
            if n:
                self.assertLess(float(row["RMSE"]), float(row["Batch_RMSE"]))
            if n <= 8:
                result = packet(c, rate, n, "Group")
                for key, value in result.items():
                    self.assertAlmostEqual(float(row[key]), value, places=10)


if __name__ == "__main__":
    unittest.main()
