"""Small checks for seed replay, restart evidence, timing, and audit failures."""

import json
import lzma
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import collect
import replay
import review


def collection():
    return {
        "kind": "collect",
        "trial": 0,
        "seed": 42,
        "search": True,
        "calibration_ns": 5,
        "fallback": False,
        "stream": "0" * 64,
        "horizon": 512,
        "timings": [
            {"path": name, "elapsed": 100, "steady": 50, "total": 150}
            for name in ("direct", "batch", "block", "pool")
        ],
    }


def fit():
    end = "f" * 64
    actions = [[0] * 37 for _ in range(7)]
    boundary = deepcopy(actions)
    boundary[4] = None
    cuts = [
        {
            "position": i,
            "bytes": 108192 if i == 127 else 381958,
            "hash": end,
            "boundary": boundary if i == 224 else None,
        }
        for i in (127, 223, 224, 225, 288, 384)
    ]
    return {
        "kind": "fit",
        "trial": 0,
        "case": {"task": "cliff", "steps": 384, "seed": 42},
        "successors": 56448,
        "legal": 225792,
        "data_ns": 1,
        "weights_ns": [1, 2],
        "identity_ns": 4,
        "verify_ns": 5,
        "timings": [
            {
                "models": n,
                "path": path,
                "elapsed": 300,
                "preparation": 10,
                "save": 1,
                "catalog": 37 if path == "cache" else 0,
                "payload": 963344 if path == "cache" else 0,
                "refreshes": [14 if path == "cache" else 0] * n,
                "fallback": False,
            }
            for n in (1, 2)
            for path in ("cursor", "cache", "repeat")
        ],
        "fits": [
            {
                "steps": 384,
                "bytes": 381958,
                "identity": s * 64,
                "loss": end,
                "state": end,
                "actions": deepcopy(actions),
            }
            for s in "01"
        ],
        "recovery": [{"processes": 5, "cuts": deepcopy(cuts)} for _ in range(2)],
    }


class Tests(unittest.TestCase):
    def test_replay_counts(self):
        self.assertEqual(next(replay.words(1)), 14971601782005023387)
        self.assertEqual(replay.replay("lake", 42)[384], (13037, 52148))
        self.assertEqual(replay.replay("inventory", 42)[768], (42240, 196808))
        self.assertEqual(replay.dimensions("inventory"), (39120, 137732))

    def test_family_limits_and_ties(self):
        tail = lambda k: 2 * sum(math.comb(32, i) for i in range(k)) / 2**32
        self.assertLess(36 * tail(7), 0.05)
        self.assertGreater(36 * tail(8), 0.05)
        scores = review.summarize(list(range(1, 33)), True)
        self.assertEqual(
            (scores["lower"], scores["upper"], scores["ratio"]), (7, 26, 16.5)
        )
        self.assertEqual(scores["ties"], 1)
        self.assertEqual(review.summarize([1.05] * 32, True)["faster"], 0)
        self.assertEqual(review.summarize([2] * 32, False)["faster"], 0)
        self.assertEqual(review.summarize([2] * 32, True)["faster"], 1)
        with self.assertRaises(ValueError):
            review.summarize([2] * 31, True)

    def test_incomplete_timing(self):
        row = collection()
        review.check_collection(row, 0, 42, True)
        row["timings"][1]["total"] += 1
        with self.assertRaisesRegex(ValueError, "timer"):
            review.check_collection(row, 0, 42, True)
        row = collection()
        row["timings"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            review.check_collection(row, 0, 42, True)

    def test_corrupt_checkpoint_evidence(self):
        row = fit()
        review.check_fit(row, 0, 42, "cliff", 384)
        for key, value in (("hash", "1" * 64), ("position", 383), ("bytes", 0)):
            changed = deepcopy(row)
            changed["recovery"][0]["cuts"][-1][key] = value
            with self.assertRaises(ValueError):
                review.check_fit(changed, 0, 42, "cliff", 384)
        row["recovery"][0]["cuts"][2]["boundary"][1][0] = 1
        with self.assertRaisesRegex(ValueError, "synchronize"):
            review.check_fit(row, 0, 42, "cliff", 384)

    def test_numerical_and_decision_failures(self):
        a, b = fit(), fit()
        review.crosscheck(a, b)
        b["fits"][1]["loss"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "numerical"):
            review.crosscheck(a, b)
        b["fits"][0]["actions"][2][2] = 2
        with self.assertRaisesRegex(ValueError, "decision"):
            review.crosscheck(a, b)
        b["fits"][0]["actions"][2][2] = 4
        with self.assertRaisesRegex(ValueError, "illegal"):
            review.check_fit(b, 0, 42, "cliff", 384)

    def test_json_and_missing_records(self):
        for bad in ('{"a":1,"a":2}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                review.read_json(bad)
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "missing or extra CPU records"),
        ):
            review.review(Path(directory))

    def test_one_missing_or_truncated_panel(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "records"
            folder.mkdir()
            for arch in review.ARCHES:
                for panel in collect.PANELS:
                    if (arch, panel) != ("x86_64", "b"):
                        (folder / f"{arch}-{panel}.jsonl.xz").touch()
            with self.assertRaisesRegex(ValueError, "x86_64-b"):
                review.review(folder, retrained=True)
            truncated = folder / "x86_64-b.jsonl.xz"
            truncated.write_bytes(lzma.compress(b"{}\n")[:-5])
            with self.assertRaises(EOFError):
                review.read_panel(truncated, "x86_64", "b", [])

    def test_changed_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x86_64-a.json"
            header = {"build": {}, "host": {"arch": "x86_64"}, "panel": "a"}
            path.write_text(json.dumps(header))
            review.check_attempt(path, header)
            header["panel"] = "b"
            with self.assertRaisesRegex(ValueError, "attempt"):
                review.check_attempt(path, header)

    def test_failed_attempt_and_changed_binary(self):
        host = {"arch": "aarch64"}
        config = {"binary": "0" * 64}
        with tempfile.TemporaryDirectory() as directory:
            records = Path(directory) / "records"
            records.mkdir()
            collect.register(records, host, config, "develop")
            with self.assertRaises(FileExistsError):
                collect.register(records, host, config, "develop")
            with lzma.open(records / "aarch64-develop.jsonl.xz", "wt") as output:
                json.dump({"panel": "develop", "host": host, "build": config}, output)
            with self.assertRaisesRegex(ValueError, "changed"):
                collect.register(records, host, {"binary": "1" * 64}, "validation")


if __name__ == "__main__":
    unittest.main()
