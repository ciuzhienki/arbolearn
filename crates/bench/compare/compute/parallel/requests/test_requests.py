"""Local checks for the paired request decoder and the screening rule."""

import subprocess
import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

import capture
import panels as p
import results as r
import review

KEYS = {"a": "00" * 32, "b": "01" * 32}


def sample(game, word, seed):
    """A one-root trace with deterministic clocks. No device is needed."""
    w = game.w
    cases = {"test": (w, 1, seed, word)}
    rows = [p.line("setup test", cases["test"])]
    for scope, method in p.arms(w):
        memory = r.payload(w, 1, scope, method)
        rows.append(
            p.line("layout test", (scope, method, int(scope == "resident"), *memory))
        )
    for group, order in enumerate(p.order(w, word)):
        ((state, key),) = p.starts(w, 1, seed, group)
        rows.append(p.line("request test", (group, state, key)))
        picks = {"dp": r.first(game.q[state]), "one": r.one(game, state)}
        picks["lazy"] = picks["dp"]
        for budget in p.BUDGETS:
            pos = (0, *game.pairs[state])
            item, _, _ = p.reference.recursive(game, pos, key, budget, Counter(), True)
            picks[f"c{budget}"] = picks[f"g{budget}"] = r.first(item["policy"])
        for turn, seq in enumerate((order, reversed(order))):
            for rank, (scope, method) in enumerate(seq):
                ns = (1000 if group == 0 else 100) + turn
                rows.append(
                    p.line(
                        "clock test",
                        (group, turn, rank, scope, method, ns, picks[method]),
                    )
                )
    return b"".join(rows), cases


def fake_map(dp=10, lazy=10, gpu32=10, gpu128=10, cpu=10):
    clocks = {
        "dp": dp,
        "lazy": lazy,
        "one": 10,
        "c32": cpu,
        "c128": cpu,
        "g32": gpu32,
        "g128": gpu128,
    }
    times = {arm: [1] + [clocks[arm[1]]] * p.GROUPS for arm in p.arms(32)}
    return r.Run(32, 1, 0, {}, times, [], {arm: Counter() for arm in times})


class RequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 123
        cls.game = p.reference.Game(4, cls.seed)
        cls.raw, cls.cases = sample(cls.game, 23, cls.seed)

    def test_inputs(self):
        cases = p.derive(KEYS)
        self.assertEqual(48, len(cases))
        self.assertEqual("abba" * 12, "".join(key[0] for key in cases))
        self.assertEqual(16, len({seed for _, _, seed, _ in cases.values()}))
        self.assertEqual(48, len({word for _, _, _, word in cases.values()}))
        self.assertTrue(all(seed >> 24 == 0x78 for _, _, seed, _ in cases.values()))
        roots = p.starts(32, 1024, self.seed, 2)
        self.assertEqual(list(range(1024)), sorted(i for i, _ in roots))
        self.assertEqual(roots[:64], p.starts(32, 64, self.seed, 2))
        self.assertNotEqual(roots, p.starts(32, 1024, self.seed, 3))

    def test_search_samples(self):
        self.assertEqual((0,), r.sample_lanes(123, 2, 1, 456))
        self.assertEqual((0, 32, 63), r.sample_lanes(123, 2, 64, 456))
        self.assertEqual((0, 1013, 1023), r.sample_lanes(123, 2, 1024, 456))
        state, key = p.starts(4, 1, self.seed, 0)[0]
        for n in (64, 1024):
            for lane in r.sample_lanes(self.seed, 0, n, key):
                # A different lane keeps its correct action. Only the sampled lane fails.
                calls = {("fresh", f"c{b}"): bytes(n) for b in p.BUDGETS}
                policies = {(state, key, b): [1, 0, 0, 0] for b in p.BUDGETS}
                calls["fresh", "c128"] = bytes(lane) + bytes([1]) + bytes(n - lane - 1)
                with self.assertRaisesRegex(ValueError, "host search"):
                    r.check_search(self.game, policies, (state, key), calls, lane)

    def test_action_prefix(self):
        (run,) = r.decode(self.raw, self.cases)

        def expand(n):
            return replace(
                run,
                n=n,
                actions=[
                    {arm: actions * n for arm, actions in row.items()}
                    for row in run.actions
                ],
            )

        medium, large = expand(64), expand(1024)
        r.check_prefixes([large, run, medium])
        action = large.actions[0]["resident", "g128"]
        large.actions[0]["resident", "g128"] = (
            action[:63] + bytes([(action[63] + 1) % 4]) + action[64:]
        )
        with self.assertRaisesRegex(ValueError, "prefix"):
            r.check_prefixes([large, run, medium])

    def test_amortization(self):
        (run,) = r.decode(self.raw, self.cases)
        self.assertEqual(("-", "-"), r.amortized([run], ("fresh", "dp")))
        arm = ("resident", "dp")
        self.assertEqual((101, Fraction(1006, 10)), r.amortized([run], arm))
        # Keep setup and measured calls from the same map. Warm timing is arbitrary.
        maps = [
            replace(
                run,
                setup={arm: setup},
                first_call={arm: first},
                pairs={arm: [99999] + [first * 2] * 5},
            )
            for setup, first in ((10, 100), (100, 10), (1, 1))
        ]
        self.assertEqual((110, 20), r.amortized(maps, arm))

    def test_payload(self):
        self.assertEqual((1072588 + 65860 + 4, 0), r.payload(4, 1, "fresh", "dp"))
        self.assertEqual((9764, 0), r.payload(32, 1, "fresh", "lazy"))
        self.assertEqual((4100, 0), r.payload(32, 1, "resident", "lazy"))
        self.assertEqual((4100, 0), r.payload(32, 1, "resident", "dp"))
        self.assertEqual(
            (4293132 + 12, 4293132 + 36 * 33 + 284), r.payload(32, 1, "fresh", "g32")
        )
        self.assertEqual(
            (12, 4293132 + 36 * 129 + 284), r.payload(32, 1, "resident", "g128")
        )

    def test_decisions(self):
        for game in (self.game, p.reference.Game(32, self.seed)):
            trace, cases = sample(game, 19, self.seed)
            (run,) = r.decode(trace, cases)
            r.evaluate(game, run, {})
            self.assertEqual(5, run.quality["fresh", "dp"]["hits"])
            self.assertEqual(0, run.quality["fresh", "dp"]["regret"])
            first = next(r.summary_rows([run], run))
            self.assertEqual((1000.5, 100.5), first[6:8])
            run.quality["fresh", "dp"]["return"] = -12
            self.assertEqual(-12, next(r.summary_rows([run], run))[13])
            action = run.actions[0]["resident", "g32"][0]
            run.actions[0]["resident", "g32"] = bytes([(action + 1) % game.w])
            r.evaluate(game, run, {})
            self.assertEqual(1, run.quality["resident", "g32"]["warm_device"])
            self.assertFalse(r.valid([run], 32))
            self.assertTrue(r.valid([run], 128))

    def test_malformed(self):
        lines = self.raw.splitlines()
        start = next(row for row in lines if row.startswith(b"request "))
        reverse = next(row for row in lines if row.startswith(b"clock test 0 1 "))
        bad = reverse[:-1] + str((int(reverse[-1:]) + 1) % 4).encode()
        for record in (
            self.raw.replace(start, start + b"0"),
            self.raw.replace(reverse, bad),
            self.raw.replace(b"clock test 1 1 0 ", b"clock test 1 1 1 "),
            self.raw.replace(b"layout test fresh dp 0 ", b"layout test fresh dp 1 "),
            self.raw.replace(b"layout test fresh dp 0 ", b"layout test fresh dp 0 1"),
            self.raw + b"extra\n",
            self.raw[:-20],
            self.raw[:-1],
        ):
            with self.assertRaises(ValueError):
                r.decode(record, self.cases)

    def test_wrong_actions(self):
        for method in ("dp", "one"):
            (run,) = r.decode(self.raw, self.cases)
            arm = ("fresh", method)
            run.actions[0][arm] = bytes([(run.actions[0][arm][0] + 1) % 4])
            with self.assertRaises(ValueError):
                r.evaluate(self.game, run, {})

    def test_timeout(self):
        failure = subprocess.TimeoutExpired("worker", p.TIMEOUT, output=b"prefix")
        with patch("capture.subprocess.run", side_effect=failure):
            raw, status, _ = capture.measure("worker", b"request")
        self.assertEqual((b"prefix", "timeout"), (raw, status))
        runtime = {
            "source": p.sha(b"source"),
            "keys": p.commitment(KEYS),
            "binary": "01" * 32,
            "status": status,
            "board": {"name": "test", "driver_version": "1", "memory.total": "1"},
        }
        with self.assertRaisesRegex(ValueError, "incomplete"):
            review.verify_session(runtime, KEYS, b"source")


class ScreenTests(unittest.TestCase):
    def test_fixed_winner(self):
        batch = [fake_map(8, 10, 10, 13)] * 4 + [fake_map(10, 8, 13, 10)] * 4
        a, b, *_ = r.screen_rows(batch)
        self.assertEqual(("stop", "dp", "-"), a[-3:])
        self.assertEqual(("stop", "lazy", "-"), b[-3:])
        batch = [fake_map(8, 10)] * 7 + [fake_map(10, 8)]
        self.assertEqual("inconclusive", r.screen(batch, "fresh", 32)[-1])
        batch = [fake_map(8, 10)] * 8
        self.assertEqual("dp", next(r.screen_rows(batch))[-1])

    def test_advance_needs_every_control(self):
        for dp, lazy, cpu, expected in (
            (10, 10, 10, "continue"),
            (9, 10, 10, "inconclusive"),
            (10, 9, 10, "inconclusive"),
            (10, 10, 9, "inconclusive"),
        ):
            batch = [fake_map(dp, lazy, 8, 8, cpu)] * 8
            self.assertEqual(expected, r.screen(batch, "fresh", 32)[-1])

    def test_veto(self):
        for method in ("one", "c128"):
            runs = [fake_map(gpu32=8) for _ in range(8)]
            arm = ("fresh", method)
            gpu = ("fresh", "g32")
            for run in runs:
                run.pairs[arm] = [999] + [8] * 5
                run.quality[arm].update(regret=5, loss4=1)
                run.quality[gpu].update(regret=5, loss4=1)
            self.assertEqual(
                ((method,), "inconclusive"), r.screen(runs, "fresh", 32)[-2:]
            )
            self.assertEqual("continue", r.screen(runs, "resident", 32)[-1])
            # A single map can fail on any of the three dimensions.
            runs[-1].pairs[arm] = [1] + [9] * 5
            self.assertEqual("continue", r.screen(runs, "fresh", 32)[-1])
            runs[-1].pairs[arm] = [1] + [8] * 5
            for metric in ("regret", "loss4"):
                runs[-1].quality[arm][metric] += 1
                self.assertEqual("continue", r.screen(runs, "fresh", 32)[-1])
                runs[-1].quality[arm][metric] -= 1
            for run in runs:
                run.pairs["fresh", "dp"] = [1] + [6] * 5
            self.assertEqual(((), "stop"), r.screen(runs, "fresh", 32)[-2:])

    def test_no_switching_controls(self):
        runs = [fake_map(gpu128=8) for _ in range(8)]
        for i, run in enumerate(runs):
            arm = ("fresh", "c32" if i < 4 else "one")
            run.pairs[arm] = [1] + [7] * 5
        self.assertEqual("continue", r.screen(runs, "fresh", 128)[-1])

    def test_pair_before_dividing(self):
        run = fake_map()
        run.pairs["fresh", "dp"] = [1, 4, 8, 24, 20, 20]
        run.pairs["fresh", "g32"] = [1, 5, 10, 30, 10, 10]
        self.assertEqual(Fraction(4, 5), r.contrast([run], "fresh", "dp", "g32")[1])
        run.quality["resident", "g32"]["service"] = 1
        self.assertEqual("invalid", r.screen([run], "fresh", 32)[-1])


if __name__ == "__main__":
    unittest.main()
