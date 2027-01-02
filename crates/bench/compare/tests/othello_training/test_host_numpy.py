"""Test the NumPy evaluator of the Rust host driver on hand-written Othello boards."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

COMPARE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(COMPARE / part) for part in ("python", "training", "tests")]

import burn_net
import host_bench as bench
import host_numpy as host

from othello_training import test_training as corpus

PASS = 64
# Speak the protocol of recurrent.rs. Every visit repeats one root action.
DRIVER = """#!{python}
import struct
import sys

batch, budget, packet, rows = map(int, sys.argv[1:])
FORCED = {action}


def predictions():
    data = [sys.stdin.buffer.read(67 * 4) for _ in range(batch)]
    return [struct.unpack("<67f", row)[2:] for row in data]


def send(*words):
    sys.stdout.buffer.write(struct.pack(f"<{{len(words)}}I", *words))
    sys.stdout.buffer.flush()


while sys.stdin.buffer.peek(1):
    moves = [min(a for a in range(65) if w[a] >= 0) for w in predictions()]
    if FORCED is not None:
        moves = [FORCED] * batch
    for _ in range(budget):
        send(batch, *(x for pair in enumerate(moves) for x in pair))
        predictions()
    send(0)
    for move in moves:
        send(move, *(budget * (a == move) for a in range(65)))
"""


def network(logit=corpus.LOGIT):
    weights = corpus.weights(logit)
    return burn_net.host_parameters({"width": 1, "blocks": 0, "weights": weights})


def board(black, white, player, passes=0):
    cells = [0] * 64
    for squares, color in ((black, 1), (white, -1)):
        for square in squares:
            cells[square] = color
    return cells, player, passes


def resident(*rows, budget=3, limit=4):
    roots = host.collect(rows)
    model = host.Resident(network(), roots, budget, limit)
    return model, model.start(roots)


def slots(row):
    return np.flatnonzero(row[2:] >= 0).tolist()


class ResidentTest(unittest.TestCase):
    def test_values_use_black_coordinates_and_priors_cover_the_legal_moves(self):
        own, other = corpus.ROOTS[0]
        _, rows = resident(board(own, other, 1), board(other, own, -1))
        self.assertEqual(rows.dtype, np.dtype("<f4"))
        # The mover's estimate is 0.5 on both boards.
        np.testing.assert_allclose(rows[:, :2], [[0, 0.5], [1, -0.5]], atol=1e-6)
        for row in rows:
            self.assertEqual(slots(row), [19, 26, 37, 44])
            np.testing.assert_allclose(
                row[[21, 28, 39, 46]], [0.4, 0.2, 0.2, 0.2], atol=1e-6
            )
            self.assertEqual(np.count_nonzero(row[2:] == -1), 61)

    def test_an_underflowed_prior_stays_legal(self):
        own, other = corpus.ROOTS[0]
        rows = host.predict(network(1000), host.collect([board(own, other, 1)]))
        self.assertEqual(slots(rows[0]), [19, 26, 37, 44])
        np.testing.assert_array_equal(rows[0, [21, 28, 39, 46]], [1, 0, 0, 0])

    def test_a_forced_pass_returns_the_turn_and_a_capture_can_end_the_game(self):
        model, rows = resident(board([0], [1], -1))
        self.assertEqual((rows[0, 0], slots(rows[0])), (1, [PASS]))
        self.assertEqual(rows[0, 2 + PASS], 1)
        rows = model.step([[0, PASS]])
        self.assertEqual((rows[0, 0], slots(rows[0])), (0, [2]))
        # White has no discs left and is next to move.
        rows = model.step([[1, 2]])
        self.assertEqual((rows[0, 0], rows[0, 1], slots(rows[0])), (1, 1, []))
        self.assertEqual(model.pool.passes[:3].tolist(), [0, 1, 0])
        self.assertEqual(np.flatnonzero(model.pool.cells[2]).tolist(), [0, 1, 2])

    def test_two_passes_score_the_board_for_black(self):
        model, rows = resident(
            board([0, 56], [7], 1), board([7], [0, 56], 1), board([0], [7], -1)
        )
        self.assertEqual([slots(row) for row in rows], [[PASS]] * 3)
        rows = model.step([[i, PASS] for i in range(3)])
        self.assertEqual([slots(row) for row in rows], [[PASS]] * 3)
        rows = model.step([[i, PASS] for i in range(3, 6)])
        self.assertEqual([slots(row) for row in rows], [[]] * 3)
        np.testing.assert_array_equal(rows[:, :2], [[0, 1], [0, -1], [1, 0]])

    def test_a_full_board_ends_without_passes_and_keeps_the_sign(self):
        white = [s for s in range(63) if s != 56]
        model, rows = resident(board([56], white, 1))
        self.assertEqual(slots(rows[0]), [63])
        # Black fills the last square but has only the bottom row.
        rows = model.step([[0, 63]])
        self.assertEqual((rows[0, 0], rows[0, 1], slots(rows[0])), (1, -1, []))
        self.assertEqual(np.count_nonzero(model.pool.cells[1] == 1), 8)

    def test_handles_are_contiguous_and_restart_with_each_group(self):
        roots = host.replay_histories([[], []])
        model = host.Resident(network(), roots, 2, 3)
        model.start(roots)
        model.step(np.array([[1, 19], [0, 26]], "<i4"))
        model.step([[2, 18]])
        histories = [[], [], [19], [26], [19, 18]]
        for stored, expected in zip(
            model.pool, host.replay_histories(histories), strict=True
        ):
            np.testing.assert_array_equal(stored[: model.used], expected)
        self.assertEqual(model.used, 5)
        self.assertEqual(model.pool_bytes, sum(x.nbytes for x in model.pool))
        with self.assertRaisesRegex(ValueError, "state pool"):
            model.step([[0, 19], [0, 26]])
        model.start(roots)
        with self.assertRaisesRegex(ValueError, "unknown parent 2"):
            model.step([[2, 18]])

    def test_wrong_requests_are_rejected_before_any_child_is_stored(self):
        model, _ = resident(board([0], [1], -1), budget=8)
        model.step([[0, PASS]])
        model.step([[1, 2]])
        before = [x.copy() for x in model.pool]
        for request, message in (
            ([[3, PASS]], "unknown parent 3"),
            ([[-1, PASS]], "unknown parent -1"),
            ([[0, 65]], "action 65 outside"),
            ([[0, -1]], "action -1 outside"),
            ([[2, PASS]], "parent 2 is terminal"),
            ([[0, 2]], "illegal action 2 at parent 0"),
            ([[1, PASS]], "illegal action 64 at parent 1"),
            ([[0, PASS], [1, 0]], "request 1: illegal action 0"),
            ([[0, PASS]] * 5, "batch limit"),
            (np.empty((0, 2), int), "batch limit"),
            ([0, PASS], "integer pairs"),
            ([[0, PASS, 0]], "integer pairs"),
            ([[0.0, 64.0]], "integer pairs"),
            ([[False, PASS]], "integer pairs"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    model.step(request)
                self.assertEqual(model.used, 3)
                for stored, expected in zip(model.pool, before, strict=True):
                    np.testing.assert_array_equal(stored, expected)
        with self.assertRaisesRegex(ValueError, "nonterminal roots"):
            model.start(host.collect([board([0, 1, 2], [], -1)]))
        with self.assertRaisesRegex(ValueError, "expected 1 nonterminal"):
            model.start(host.replay_histories([[], []]))


class RecordTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, data):
        path = self.folder / "training.json"
        path.write_text(json.dumps(data))
        return path

    def load(self, data):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            return host.load_holdout(self.write(data)), out.getvalue()

    def test_loads_only_the_holdout_and_the_final_weights(self):
        data = {**corpus.document(), "trainer": "Winograd"}
        data["final"] = corpus.weights(corpus.LOGIT, extra=37)
        (params, roots, best), text = self.load(data)
        expected = host.replay_histories([corpus.MOVES[-1]])
        for actual, wanted in zip(roots, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        self.assertEqual(
            np.flatnonzero(roots.legal[0]).tolist(), list(corpus.SCORES[-1])
        )
        self.assertEqual(np.flatnonzero(best[0]).tolist(), [19])
        self.assertEqual(params[2][35, 37], 5)
        self.assertIn("trainer=Winograd", text)
        self.assertIn("network alone: optimal=0/1", text)

    def test_rejects_records_that_disagree_with_the_rules(self):
        base = corpus.document()
        moved = corpus.document()
        moved["features"][2][0] = 1.0
        illegal = corpus.document()
        illegal["positions"][2]["values"][0][0] = 11
        for data, message in (
            (corpus.symmetric_leak(), "position 2 overlaps the training positions"),
            (moved, "features: 1 differences from NumPy"),
            (illegal, "holdout starting at position 2: .* wrong legal moves"),
            ({**base, "final": base["final"][:-1]}, "invalid parameter buffer"),
            ({**base, "holdout": 3}, "holdout leaves no training positions"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.load(data)

    def test_tree_and_separate_value_roots_cannot_leak_holdout_positions(self):
        for source in ("separate", "tree"):
            with self.subTest(source=source):
                data = corpus.document(source)
                data["value_positions"] = corpus.value_positions()
                self.load(data)
                data["value_positions"][1]["values"].pop()
                with self.assertRaisesRegex(
                    ValueError, "wrong legal moves at value position 1"
                ):
                    self.load(data)
                data["value_positions"][1] = data["positions"][-1]
                with self.assertRaisesRegex(ValueError, "value roots overlap"):
                    self.load(data)

    def run_host(self, action=None, *options):
        stubs = self.folder / "stubs"
        stubs.mkdir()
        for name in ("jax", "pgx", "mctx", "arbolearn_jax"):
            (stubs / f"{name}.py").write_text(f"raise RuntimeError('{name} loaded')\n")
        driver = self.folder / "driver"
        driver.write_text(DRIVER.format(python=sys.executable, action=action))
        driver.chmod(0o755)
        script = [sys.executable, str(COMPARE / "python" / "host_bench.py"), "cpu"]
        record = ["--record", str(self.write(corpus.document()))]
        return subprocess.run(
            [*script, *record, "--binary", str(driver), "--budget", "3", *options],
            env={**os.environ, "PYTHONPATH": str(stubs)},
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

    def test_script_drives_a_process_without_jax(self):
        result = self.run_host(37, "--packets", "1", "2", "--repeats", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [s for s in result.stdout.splitlines() if s.startswith("ModelSearch")]
        self.assertEqual(len(lines), 2)
        for line, packet, fill in zip(lines, (1, 2), ("1.000", "0.500"), strict=True):
            fields = dict(item.split("=", 1) for item in line.split()[1:])
            expected = {
                "batch": "1",
                "budget": "3",
                "samples": "2",
                "optimal": "0/1",
                "packet": str(packet),
                "row_limit": str(packet),
                "recurrent_calls": "6",
                "recurrent_rows": "6",
                "fill": fill,
                "temp_bytes": "None",
            }
            self.assertEqual(expected, {key: fields[key] for key in expected})

    def write_trace_reader(self, moves, visits):
        driver = self.folder / "othello"
        driver.write_text(
            f"#!{sys.executable}\nimport sys\n"
            "assert sys.argv[1] == '--trace-training'\n"
            "assert sys.argv[3:] == ['1', '3', '2', '1']\n"
            f"print({json.dumps({'actions': moves, 'visits': visits})!r})\n"
        )
        driver.chmod(0o755)
        return driver

    def test_reads_an_independent_search_trace(self):
        (_, roots, _), _ = self.load(corpus.document())
        best, other = np.flatnonzero(roots.legal[0])[:2]
        visits = np.zeros_like(roots.legal, dtype=int)
        visits[0, best] = 2
        visits[0, other] = 1
        reader = self.write_trace_reader([int(best)], visits.tolist())
        result = self.run_host(
            None, "--packets", "2", "--rows", "1", "--compare-rust", reader
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "vs_rust different_moves=0/1 different_visit_rows=1/1", result.stdout
        )

    def test_rejects_an_incomplete_rust_trace(self):
        reader = self.write_trace_reader([19], [[3, 0]])
        result = self.run_host(
            None, "--packets", "2", "--rows", "1", "--compare-rust", reader
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid Rust decision trace", result.stderr)

    def test_script_reports_an_illegal_request(self):
        result = self.run_host(0)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("illegal action 0 at parent 0", result.stderr)

    def test_script_rejects_a_batch_that_does_not_divide_the_holdout(self):
        result = self.run_host(None, "--batches", "2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must divide the recorded holdout of 1", result.stderr)

    def test_record_options_fix_the_cpu_and_need_no_dataset(self):
        args = bench.parse_args(["--record", "a.json"])
        self.assertEqual((args.device, args.record), ("cpu", Path("a.json")))
        self.assertEqual((args.batches, args.packets, args.repeat), (None, [1], 3))
        for flag in ("--repeat", "--repeats"):
            args = bench.parse_args(["cpu", "--record=a.json", flag, "5"])
            self.assertEqual(args.repeat, 5)
        for bad in (
            ["gpu"],
            ["--compare"],
            ["--width", "8"],
            ["--packets", "0"],
            ["--rows", "0"],
            ["--repeats", "0"],
            ["--batches", "0"],
            ["--batches", "8", "--budget", str(2**31)],
        ):
            with (
                self.subTest(bad=bad),
                contextlib.redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                bench.parse_args([*bad, "--record", "a.json"])
            self.assertIn("error:", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
