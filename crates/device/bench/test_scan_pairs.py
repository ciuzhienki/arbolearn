"""Check the scan coordinator without loading NumPy or an extension."""

import csv
import io
import multiprocessing
import os
import sys
import time
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import scan_pairs
else:
    import scan_pairs


def stalled(pipe, args, library):
    pipe.send(os.getpid())
    time.sleep(10)


class ScanPairs(unittest.TestCase):
    def simulate(self, pairs=None, after="B"):
        starts, calls = [], []

        class Pipe:
            def __init__(self, name):
                starts.append(name)
                self.name = name
                self.response = (2, 1, "td0.stream")
                self.count = 0

            def recv(self):
                return self.response

            def send(self, active):
                if not active:
                    self.response = None
                    return
                calls.append(self.name)
                scale = 1 if self.name == "A" else 2
                start = self.count * 4 - 3
                samples = [scale * i for i in range(start, start + 4)]
                self.response = (samples if self.count else [999] * 4, scale * 1e-13)
                self.count += 1

        @contextmanager
        def worker(args, library):
            yield Pipe(library)

        timing = SimpleNamespace(
            balanced=lambda order, turn: order if turn == 1 else order[::-1],
            p95=lambda values: sorted(values)[37],  # Rank 38 of 40.
        )
        args = SimpleNamespace(
            before="A", after=after, fresh_pairs=pairs, seconds_per_case=0, timeout=None
        )
        with (
            patch.dict(sys.modules, {"_timing": timing}),
            patch.object(scan_pairs, "worker", worker),
            redirect_stdout(io.StringIO()) as output,
        ):
            scan_pairs.scan(args)
        return list(csv.DictReader(io.StringIO(output.getvalue()))), starts, calls

    def test_pairs_reverse_workers_but_keep_ratios_and_errors_oriented(self):
        rows, starts, calls = self.simulate(2)
        self.assertEqual(starts, list("ABBA"))
        self.assertEqual(calls, list("AB" + "ABBA" * 5 + "BA" + "BAAB" * 5))
        self.assertEqual(
            [(r["pair"], r["order"]) for r in rows], [("1", "AB"), ("2", "BA")]
        )
        for row in rows:
            self.assertEqual(row["n_each"], "40")
            self.assertEqual(
                [float(v) for v in list(row.values())[4:12]],
                [20.5, 41, 2, 38, 76, 2, 1e-13, 2e-13],
            )

    def test_default_columns_and_identical_files(self):
        rows, starts, _ = self.simulate(after="A")
        self.assertEqual(starts, ["A", "A"])
        (row,) = rows
        self.assertEqual(
            ",".join(row),
            "steps,lanes,case,n_each,before_ms,after_ms,ratio,before_p95_ms,"
            "after_p95_ms,ratio_p95,before_max_abs,after_max_abs",
        )
        self.assertEqual((float(row["ratio"]), float(row["ratio_p95"])), (1, 1))

    def test_timeout_reaps_worker_on_reply_or_exit(self):
        args = SimpleNamespace(timeout=0.02)
        for phase in ("reply", "exit"):
            with (
                self.subTest(phase=phase),
                patch.object(scan_pairs, "measure", stalled),
            ):
                with (
                    self.assertRaisesRegex(TimeoutError, phase),
                    scan_pairs.worker(args, None) as pipe,
                ):
                    pid = scan_pairs.receive(pipe, 5)
                    if phase == "reply":
                        scan_pairs.receive(pipe, args.timeout)
                self.assertNotIn(
                    pid, [p.pid for p in multiprocessing.active_children()]
                )

    @unittest.skipUnless(hasattr(os, "sched_setaffinity"), "needs CPU affinity")
    def test_pair_and_timeout_options(self):
        root = Path(__file__).resolve().parents[3]
        common = ["--workspace", str(root), "--before", __file__, "--after", __file__]
        args = scan_pairs.parse_args(common + ["--fresh-pairs", "3", "--timeout", "5"])
        self.assertEqual((args.fresh_pairs, args.timeout), (3, 5))
        for flags in (["--fresh-pairs", "0"], ["--timeout", "0"], ["--timeout", "nan"]):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                scan_pairs.parse_args(common + flags)


if __name__ == "__main__":
    unittest.main()
