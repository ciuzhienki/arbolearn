"""Check affinity, ordering, and rejection with small offline inputs."""

import itertools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import placement as p
from results import audit

KEYS = ("00" * 32, "ff" * 32)


def fixture():
    inputs = {}
    for req in p.requests("audit", KEYS):
        inputs[req.cell] = {
            "mode": req.mode,
            "n": req.n,
            "start": req.start,
            "budget": req.budget,
            "action": [0] * req.n,
            "visits": [req.budget, *([0] * 64)] * req.n,
            "trace": [[(0, req.start + i) for i in range(req.n)]],
            "logical": 2 * req.n,
            "terminal": 0,
            "padding": 0,
            "tree_bytes": 1,
            "workspace_bytes": req.start,
            **{key: [0.0] * (req.n * p.check.WIDTHS[key]) for key in p.check.REALS},
        }
    return inputs, [{0: 1, 1: -1} for _ in range(256)]


class Design(unittest.TestCase):
    def test_order(self):
        self.assertEqual(len(p.requests("audit", KEYS)), 96)
        plans = {}
        masks = []
        for i in range(8):
            a, b = p.JOBS[2 * i + 1 : 2 * i + 3]
            x, y = (p.mask(name, (2, 1)) for name in (a, b))
            self.assertEqual(sorted(map(len, (x, y))), [1, 2])
            masks.append((min(x, y, key=len)[0], len(x)))
            left, right = p.requests(a, KEYS), p.requests(b, KEYS)
            self.assertEqual(left, right)
            self.assertEqual(len(left), 112)
            self.assertEqual(len({r.name for r in left}), 112)
            for start in range(0, 112, 4):
                group = left[start : start + 4]
                first = group[0]
                name = i // 4, first.phase, first.budget, first.start, first.n
                plans.setdefault(name, []).append([r.mode for r in group])
        self.assertEqual(
            Counter(masks),
            Counter({(a, b): 2 for a, b in itertools.product((1, 2), repeat=2)}),
        )
        self.assertEqual(len(plans), 56)
        for rows in plans.values():
            for col in zip(*rows, strict=True):
                self.assertCountEqual(col, p.order.MODES)
            self.assertCountEqual(
                [v for row in rows for v in itertools.pairwise(row)],
                itertools.permutations(p.order.MODES, 2),
            )

    def test_topology(self):
        p.physical([[0, 0], [0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            p.physical([[0, 0], [0, 1], [0, 1]])

    def test_build(self):
        base = {"package_id": "example#cubecl-common@0.11.4"}
        cfg = {**base, "reason": "build-script-executed", "cfgs": ["multi_threading"]}
        lib = {
            **base,
            "reason": "compiler-artifact",
            "target": {"name": "cubecl_common"},
            "features": ["std"],
            "profile": {"opt_level": "3"},
        }
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "build"
            log.write_text(json.dumps(cfg) + "\n" + json.dumps(lib))
            self.assertEqual(p.build(log)["features"], ["std"])
            log.write_text(json.dumps(lib))
            with self.assertRaises(ValueError):
                p.build(log)

    def test_replay(self):
        inputs, labels = fixture()
        inputs["host", 32, 128, 1]["value"][0] = 0.5
        self.assertEqual(audit(inputs, labels)[0]["host_real_roots"], 1)
        key = "queue", 32, 128, 1
        inputs[key]["value"][0] = -0.0
        with self.assertRaises(ValueError):
            audit(inputs, labels)
        inputs[key]["value"][0] = 0.0
        inputs[key]["action"][0] = 1
        with self.assertRaises(ValueError):
            audit(inputs, labels)
        for mode in p.order.MODES:
            inputs[mode, 32, 128, 1]["action"][0] = 1
        with self.assertRaises(ValueError):
            audit(inputs, labels)


if __name__ == "__main__":
    unittest.main()
