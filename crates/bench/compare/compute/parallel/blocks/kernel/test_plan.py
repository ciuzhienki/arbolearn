"""Offline protocol invariants. No label files, CUDA libraries or clocks required."""

import hashlib
import itertools
import unittest
from array import array
from collections import Counter
from unittest.mock import Mock, patch

import samples
from plan import (
    BATCHES,
    HORIZONS,
    PAGES,
    SPECS,
    case,
    devices,
    endpoints,
    prefix,
    request,
)


class TestScreen(unittest.TestCase):
    def test_disjoint_instances_nested_prefixes(self):
        for n, b in zip((1024, 1024, 192, 6), BATCHES, strict=True):
            rows = [case(p, i) for p in PAGES for i in range(b)]
            self.assertEqual(len(set(rows)), 6 * b)
            self.assertEqual(len({i for i, _, _ in rows}), n)
            settings = itertools.product(range(3), (4, 64))
            self.assertEqual(Counter(x[1:] for x in rows), dict.fromkeys(settings, b))
        self.assertEqual(request(range(1024), 1, 1), b"0 168 64\n")

    def test_layout(self):
        for n in (1, 3, 7):
            rows = [i for i in range(35)]
            want = array("d", [x for x in rows if x % 7 < n])
            self.assertEqual(
                prefix(array("d", rows), 7, n), hashlib.sha256(want).hexdigest()
            )
        with self.assertRaises(ValueError):
            prefix(array("d", [1]), 2, 1)

    def test_balanced(self):
        self.assertEqual(
            Counter((slot, s) for _, slot, s in devices()),
            dict.fromkeys(itertools.product(range(4), SPECS), 1),
        )
        for cycle in range(4):
            for spec in SPECS:
                orders = Counter(tuple(endpoints(p, cycle, spec)) for p in PAGES)
                k = 1 if spec.stride else 3
                self.assertEqual(len(orders), 6 // k)
                self.assertEqual(set(orders.values()), {k})

    def test_launch(self):
        self.assertEqual(
            [(s.method, s.stride, s.rounds, s.start) for s in SPECS],
            [
                ("full", 0, 0, 0),
                ("root", 0, 0, 0),
                ("newton", 8, 4, 2),
                ("jacobi", 64, 6, 2),
            ],
        )
        for h, b, s in itertools.product(HORIZONS, BATCHES, SPECS):
            _, grid, threads, shared = s.shape(h, b)
            if s.stride:
                self.assertEqual(
                    (grid, threads, shared), (b, max(32, h // s.stride), 16 * h)
                )
            else:
                self.assertEqual((grid, threads, shared), ((b + 31) // 32, 32, 0))
            self.assertEqual(
                s.sizes(h, b)["out"], 6 * b * (1 if s.method == "root" else h)
            )

    def test_timer_and_captures(self):
        gpu = Mock()
        reset, capture, run = Mock(), Mock(return_value="bytes"), Mock()
        with patch.object(samples, "clock", side_effect=iter(range(100))):
            record = samples.times(gpu, [(run, ())], reset, capture)
        self.assertEqual(record["wall_ns"], [1] * 5)
        self.assertEqual(record["warm_ns"], [1])
        self.assertEqual(record["group_ns"], 1)
        self.assertEqual(run.call_count, 9)
        self.assertEqual(gpu.sync.call_count, 7)
        self.assertEqual(reset.call_count, 3)
        self.assertEqual(capture.call_count, 2)
        with self.assertRaisesRegex(ValueError, "wall result"):
            samples.times(gpu, [], reset, Mock(side_effect=[1, 2]))
