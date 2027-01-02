"""Offline controls with no study key, measured board, or engine installation."""

import json
import tempfile
import unittest
from collections import Counter
from decimal import Decimal
from itertools import groupby, permutations
from pathlib import Path

import calibrate
import engine
import metrics
import outcomes
import plans
import positions
import replay
import review
import screen
import timing
from positions import PASS, P, Q, encode, weights

KEY = bytes(range(32))


class PositionTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(
            [positions.coordinate(i) for i in (0, 8, 360, PASS)],
            ["A19", "J19", "T1", "pass"],
        )
        policy = [Decimal("0.45"), Decimal("0.55"), 0] + [-1] * (PASS - 3) + [0]
        obj = {
            "rootInfo": {
                "currentPlayer": "W",
                "visits": 1,
                "winrate": Decimal("0.75000000025"),
            },
            "moveInfos": [],
            "turnNumber": 1,
            "isDuringSearch": False,
            "policy": policy,
        }
        w, vector = positions.decode(obj, 1, True)
        self.assertEqual(w, 500000000)
        self.assertEqual(positions.signed(w, 0), -500000000)
        self.assertEqual(positions.signed(w, 1), 500000000)
        self.assertEqual(plans.legal(vector), (0, 1, 2, 361))
        self.assertEqual(vector[2], 1)
        self.assertEqual(vector[PASS], 1)
        with self.assertRaisesRegex(ValueError, "turn"):
            positions.decode(obj, 4, True)
        obj["rootInfo"]["visits"] = 2
        with self.assertRaisesRegex(ValueError, "unexpected search"):
            positions.decode(obj, 1, True)

    def test_streams(self):
        p = [1] + [0] * (PASS - 1) + [P - 1]
        self.assertEqual(positions.continuation(KEY, 0, 233, p), 0)
        a, b, c = (
            plans.Tape(KEY, arm, 7, 133) for arm in ("tickets", "tickets", "prefix")
        )

        def sequence(t):
            return [t.randrange(2**120 + 11) for _ in range(128)]

        draws = sequence(a)
        self.assertGreater(a.page, 1)
        self.assertEqual(draws, sequence(b))
        self.assertNotEqual(draws, sequence(c))

    def test_boundary(self):
        p = (71667872, 21745021, 21745021)
        a, b, _ = weights(p, (0, 0, 0), 1)
        for bits in (0, 96):
            self.assertEqual(plans.reserve(p, a, b, (0, 1, 2), 1, bits), 1)
        a, b, _ = weights((1,), (Q,), 4)
        self.assertEqual(plans.reserve((1,), a, b, (0,), 4), 1)

    def test_order(self):
        wide = []
        narrow = []
        for (phase, games), rows in groupby(plans.schedule(), key=lambda r: r[:2]):
            order = tuple(arm for _, _, arm in rows)
            if len(games) == 1:
                narrow.append(order)
            else:
                self.assertEqual(games, list(range(16)))
                self.assertEqual(order[0], plans.ARMS[phase])
                wide.append(order)
        self.assertEqual(len(wide), 3)
        self.assertEqual(
            Counter(narrow), {order: 8 for order in permutations(plans.ARMS)}
        )
        self.assertEqual(narrow[::2], narrow[1::2])
        for phase in range(3):
            group = narrow[phase * 16 : phase * 16 + 16]
            for a, b in permutations(plans.ARMS, 2):
                self.assertEqual(sum(r.index(a) < r.index(b) for r in group), 8)
        self.assertEqual([plans.at(i, 1) for i in range(3)], [9, 98, 215])

    def test_calibration_ties(self):
        records = [
            {"times": [3] * 7, "point": list(pt), "rows": 4624, "batches": 100}
            for pt in calibrate.ORDER
        ]
        self.assertEqual(calibrate.choose(records), (16, 16))
        records[-1]["times"][-1] += 1
        self.assertEqual(calibrate.choose(records), (32, 32))
        records[1]["rows"] -= 1
        with self.assertRaisesRegex(ValueError, "calibration work"):
            calibrate.choose(records)

    def test_physical(self):
        log = """KataGo v1.14.1
Using OpenCL Device 0: test (1)
FP16Storage false FP16Compute false
Loaded tuning parameters from: test
NN rows: 12
NN batches: 5
All cleaned up
"""
        self.assertEqual(
            engine.counters(log, 6, "test", False), {"rows": 12, "batches": 5}
        )
        with self.assertRaisesRegex(ValueError, "row budget"):
            engine.counters(log, 12, "test", False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            engine.counters(log + "NN rows: 12\n", 6, "test", False)

    def test_learning(self):
        flat = metrics.examine((1, 2, 2), (0, 0, 0), 1, 4)
        learned = flat["learning"]
        for label in ("label", "interpolate", "prefix", "mixture", "signed"):
            self.assertEqual(learned[label]["mse"], 0)
        self.assertGreater(learned["tickets"]["mse"], 0)
        lone = metrics.examine((11,), (Q,), 4, 1)
        self.assertEqual(lone["budget"]["successor_requests"], 1)
        self.assertEqual(lone["learning"]["importance"]["mse"], 0)
        self.assertEqual(lone["quality"]["best"]["hit"], 1)
        mixed = metrics.examine((1, 1, 1, 1), (Q, Q, 0, -Q), 1, 4)
        self.assertGreater(mixed["quality"]["target"]["gain"], 0)
        self.assertGreater(mixed["quality"]["target"]["hit"], 0.5)
        self.assertLess(mixed["quality"]["target"]["vs_mode"], 0)
        self.assertGreater(mixed["learning"]["tickets"]["alignment"], 0)
        self.assertEqual(mixed["learning"]["prior"]["alignment"], 0)


class Stub:
    """Stub only the inference service. Legal histories have separate independent tests."""

    prior = [P // 4] * 3 + [0] * (PASS - 3) + [P // 4]

    def __init__(self):
        self.waves = []

    def ask(self, histories, *, policy):
        self.waves.append(
            {
                "count": len(histories),
                "response_ns": 1,
                "prepare_ns": 1,
                "received": 100,
                "encoded": 200,
                "policy": policy,
            }
        )
        if policy:
            return [(0, self.prior) for _ in histories]
        return [((h[-1] % 3 - 1) * Q, ()) for h in histories]


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stub = Stub()
        states = {
            (g, t): (g,) * t
            for g in range(16)
            for t in [plans.at(i, g) for i in range(3)]
        }
        cls.snapshots = {key: (value, 0, stub.prior) for key, value in states.items()}
        cls.wire = [
            encode(screen.measure(stub, KEY, states, phase, games, arm))
            for phase, games, arm in plans.schedule()
        ]
        cls.meta = {"waves": stub.waves}

    def test_interleaved(self):
        calls, dense = replay.delivery(map(json.loads, self.wire), self.snapshots, KEY)
        tables, decision = timing.delivery(calls, self.meta)
        self.assertEqual(len(dense), 48)
        self.assertEqual(decision["agreement"], 1)
        self.assertEqual(len(tables["service"]), 24)
        self.assertEqual(len(tables["pairs"]), 24)
        self.assertEqual(timing.tail(list(range(1, 17))), 16)
        self.assertEqual(timing.tail(list(range(1, 49))), 46)
        group = metrics.menu(next(iter(dense.items())))
        fake = [{**row, "game": g, "phase": t} for g, t in dense for row in group]
        results, _ = outcomes.analyze(fake)
        self.assertEqual(len(results["quality"]), 112)
        self.assertEqual(results["effect"][0]["se"], 0)
        with self.assertRaisesRegex(ValueError, "incomplete panel"):
            outcomes.analyze(fake[:-1])

    def test_drift(self):
        rows = list(map(json.loads, self.wire))
        self.assertEqual(rows[0]["arm"], "dense")
        job = rows[0]["jobs"][0]
        job["q"][0] -= 1
        for pair in job["winners"]:
            if pair[0] == job["ids"][0]:
                pair[1] -= 1
        rows[0]["roots"][0][0] = 7
        calls, _ = replay.delivery(iter(rows), self.snapshots, KEY)
        tables, decision = timing.delivery(calls, self.meta)
        self.assertEqual(max(row["white_error"] for row in tables["drift"]), 7)
        self.assertEqual(max(row["score_error"] for row in tables["drift"]), 1)
        self.assertEqual(decision["agreement"], 0)
        self.assertEqual(decision["service_gate"], 0)

    def test_learning_gate(self):
        columns = ("prefix", "mixture", "label", "importance", "interpolate")
        costs = {c: {"mse": 0.25} for c in columns}
        costs["tickets"] = {"mse": 0.20}
        rows = [
            {"phase": i, "quality": {"target": {"gain": 0.001}}, "learning": costs}
            for i in range(3)
        ]
        self.assertEqual(outcomes.direct(rows)["learning_gate"], 1)
        for challenger in (0.18, 0.20 + 1e-12):
            costs["interpolate"]["mse"] = challenger
            decision = outcomes.direct(rows)
            self.assertEqual(decision["beats_interpolate"], 0)
            self.assertEqual(decision["learning_gate"], 0)
            self.assertEqual(decision["model_gate"], 1)

    def test_sensors(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sensors"
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "sensor"):
                replay.device(path)
            row = "stamp, 4, 126, [N/A], 48, 560.0"
            path.write_text(row + "\n" + row[:-1])
            data = replay.device(path)
            self.assertEqual(data["dropped_tail"], 1)
            self.assertEqual(data["watts_missing"], 1)
            self.assertEqual(data["watts_mean"], "NA")
            self.assertEqual(data["gpu_peak"], 4)
            path.write_text(row + "\nstamp, 5\n")
            with self.assertRaises(ValueError):
                replay.device(path)

    def test_damage(self):
        rows = list(map(json.loads, self.wire))
        rows[1]["jobs"][0]["winners"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "packet replay"):
            replay.delivery(iter(rows), self.snapshots, KEY)
        rows = list(map(json.loads, self.wire))
        rows[1]["times"][0] = 0
        with self.assertRaisesRegex(ValueError, "clock"):
            replay.delivery(iter(rows), self.snapshots, KEY)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            with self.assertRaisesRegex(ValueError, "missing or unexpected"):
                replay.read(directory, KEY)
            summary = {"tab.tsv": review.table([{"value": 0.5}])}
            path = directory / "tab.tsv"
            path.write_bytes(b"value\n0.5\n")
            review.compare(summary, directory)
            path.write_bytes(b"value\n0.6\n")
            with self.assertRaisesRegex(ValueError, "summary mismatch"):
                review.compare(summary, directory)


if __name__ == "__main__":
    unittest.main()
