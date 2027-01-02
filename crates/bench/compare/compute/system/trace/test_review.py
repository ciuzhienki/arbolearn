# usage: python3 -BS test_review.py
"""Check synthetic traces, including layout changes with identical learner values."""

import csv
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analysis as a
import readout
import review
import runner


def synthetic(mode):
    _, schedule = a.model.replay(a.SEED, "mix")
    rows = []
    params = bytes(4 * runner.PARAMS)
    param_hash = runner.sha(params)
    for t, ((n, _, _), width) in enumerate(
        zip(schedule, a.widths(mode, schedule), strict=True), 1
    ):
        activation = runner.sha(bytes(4 * n * 127))
        vector = runner.sha(bytes(4 * n))
        rows.append(
            [
                t,
                t,
                n,
                width,
                0,
                activation,
                *([vector] * 3),
                *([param_hash] * 5),
            ]
        )
    layout, refresh, _ = a.layout(mode)
    return {
        "steps": rows,
        "tensors": {
            "online": params.hex(),
            "target": params.hex(),
            "hidden": bytes(4 * 127 * 4).hex(),
            "decisions": [bytes(16).hex()] * 3,
            "final": [params.hex()] * 4,
        },
        "footer": {
            "id": mode,
            "cuts": a.cuts(mode),
            "restarts": len(a.cuts(mode)),
            "initial": runner.sha(b"start"),
            "layout": layout,
            "projected": None
            if refresh is None
            else {"refresh": refresh[0], "index": refresh[1], "activation": [0] * 127},
            "endpoint": {
                "state": a.state([params] * 4),
                "losses": runner.sha(bytes(8 * 384)),
                "greedy": [[0] * 13] * 2,
            },
        },
    }


class Replay(unittest.TestCase):
    def test_all_cuts_and_table_order(self):
        _, rows = a.model.replay(a.SEED, "mix")
        self.assertEqual(a.cuts(7), [31, 196, 289])
        self.assertEqual(a.cuts(8), [])
        self.assertEqual(a.cuts(9), a.cuts(7))
        self.assertEqual(
            [a.widths(i, rows)[31] for i in range(10)],
            [10, 1, 10, 1, 10, 1, 10, 1, 0, 2],
        )
        self.assertEqual([a.widths(i, rows)[196] for i in (0, 2)], [13, 12])
        self.assertEqual([a.layout(i)[1] for i in (0, 1, 8)], [(29, 7), (32, 0), None])
        before, after = a.layout(4)[2]
        self.assertEqual(len(before), 9)
        self.assertEqual(set(before), set(after))
        self.assertNotEqual(before, after)
        self.assertEqual(len({a.layout(i)[0] for i in range(10)}), 10)

    def test_geometry_does_not_enter_numerical_comparisons(self):
        traces = [synthetic(i) for i in range(10)]
        self.assertTrue(
            all(a.equal(t, traces[0]) for i, t in enumerate(traces) if i != 8)
        )
        self.assertFalse(a.equal(traces[8], traces[0]))
        self.assertTrue(a.equal(traces[8], traces[8]))
        self.assertFalse(a.attribution(traces)["singleton_implicated"])
        for mask in (1, 3, 5, 7):
            traces[mask]["steps"][31][5] = runner.sha(b"other")
        self.assertTrue(a.attribution(traces)["singleton_implicated"])
        self.assertFalse(a.attribution(traces)["target_hidden_changed"])
        traces[9]["steps"][31][3] = 3
        self.assertFalse(a.attribution(traces)["singleton_implicated"])
        traces[9]["steps"][31][3] = 2
        traces[3]["steps"][207][13] = runner.sha(b"interaction")
        self.assertFalse(a.attribution(traces)["groups"])
        self.assertEqual(
            a.difference(traces[1]["steps"], traces[3]["steps"])["target"], (208, 1)
        )
        traces[3]["steps"][207][13] = traces[1]["steps"][207][13]
        traces[9]["footer"]["projected"]["activation"][0] = 1
        self.assertFalse(a.attribution(traces)["padding_restored_trace"])

    def test_trajectory_consistency(self):
        case = synthetic(3)
        _, rows = a.model.replay(a.SEED, "mix")
        initial = case["footer"]["initial"]
        review.trace_info(case, 3, initial)
        review.steps(case, 3, rows)
        review.tensors(case)
        marker = case["footer"]["projected"]
        case["footer"]["projected"] = None
        with self.assertRaises(ValueError):
            review.trace_info(case, 3, initial)
        case["footer"]["projected"] = marker
        partial = list(review.rounding([case]))
        self.assertEqual(len(partial), 5)
        self.assertEqual([r["both"] for r in partial], [127] * 5)
        with self.assertRaisesRegex(ValueError, "identity"):
            review.trace_info(case, 1, initial)
        for i, j, value in [
            (31, 1, 31),
            (31, 3, 2),
            (27, 13, runner.sha(b"bad")),
            (291, 4, 1),
        ]:
            was = case["steps"][i][j]
            case["steps"][i][j] = value
            with self.assertRaises(ValueError):
                review.steps(case, 3, rows)
            case["steps"][i][j] = was
        case["tensors"]["target"] = (bytes([1]) * runner.PARAMS * 4).hex()
        with self.assertRaisesRegex(ValueError, "tensor"):
            review.tensors(case)

    def test_read_exact_binary_frame(self):
        n = 4
        frame = runner.HEADER.pack(1, 1, n, 10, 0) + bytes(
            4 * (130 * n + 5 * runner.PARAMS)
        )
        output = runner.compact(io.BytesIO(frame + b"{}\n"), 1)
        self.assertEqual(output["steps"][0][:5], [1, 1, 4, 10, 0])
        self.assertEqual(output["steps"][0][5], runner.sha(bytes(4 * n * 127)))
        for data in (frame[:-1], runner.HEADER.pack(1, 2, n, 10, 0), b""):
            with self.assertRaises(ValueError):
                runner.compact(io.BytesIO(data), 1)

    def test_historical_gate(self):
        with (review.build.window.HERE / "mismatch.tsv").open() as stream:
            records = list(csv.DictReader(stream, delimiter="\t"))
        entries = [
            {row["field"]: row[key] for row in records} | {"greedy": [[0] * 13] * 2}
            for key in ("cursor", "cursor", "resume")
        ]
        header = {
            "seed": a.SEED,
            "replay": a.model.replay(a.SEED, "mix")[0],
            "anchors": entries,
        }
        review.anchors(header)
        entries[2]["greedy"][0][0] = 1
        review.anchors(header)
        entries[2]["state"] = entries[0]["state"]
        with self.assertRaisesRegex(ValueError, "attribution"):
            review.anchors(header)

    def test_reconstruct_exports_and_rounding(self):
        values = range(2418)
        data = struct.pack("<2418f", *values)
        restored = struct.unpack("<2418d", a.export(data))
        k = 14 * 127
        self.assertEqual(restored[k : k + 5], tuple(k + 127 * i for i in range(5)))
        self.assertEqual(restored[-5:], tuple(values[-5:]))
        weights = [0.0] * 2418
        weights[0] = 1.0
        weights[13 * 127] = -0.25
        weights[13 * 127 + 1] = -1.0
        visible = a.projection(struct.pack("<2418f", *weights))
        self.assertEqual(visible[0], (0x3F400000, 0x3F400000))
        self.assertEqual(visible[1], (0, 0))
        changed = bytes(4 * 127 * 4 - 1) + bytes([1])
        self.assertNotEqual(a.activations(changed)[0], a.activations(changed)[3])
        with self.assertRaises(ValueError):
            a.activations(changed[:-1])

    def test_missing_trace_is_an_error(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            review.records(Path(tmp))

    def test_partial_evidence_survives_a_child_failure(self):
        raw = io.BytesIO(b"running 1 test\nTRACE1\n{}\n")
        with (
            tempfile.TemporaryFile(mode="w+") as partial,
            patch.object(
                runner, "compact", side_effect=[{"id": 0}, ValueError("interrupted")]
            ),
            self.assertRaisesRegex(ValueError, "interrupted"),
        ):
            try:
                runner.read(raw, partial)
            finally:
                partial.seek(0)
                self.assertEqual(partial.read(), '{}\n{"id":0}\n')

    def test_reject_mixed_processors(self):
        with self.assertRaisesRegex(ValueError, "mixed CPU"):
            runner.processor("CPU part: 0xd0c\nCPU part: 0xabc")

    def test_offline_reads_require_matching_observed_values(self):
        traces = [synthetic(i) for i in range(10)]
        _, result = readout.compute(traces[0], traces[0])
        self.assertEqual(result[0], bytes(16))
        self.assertEqual(result[1], readout.packed([-0.05, 1.15, 0.4, 0.0]))
        self.assertEqual(result[2], readout.packed([0.0125, -0.25, -0.1, 0.0]))
        self.assertAlmostEqual(struct.unpack("<f", result[3])[0], 0.1828125)
        self.assertEqual(len(list(readout.checks(traces))), 9)
        for i in (0, 7):
            traces[i]["tensors"]["decisions"] = [raw.hex() for raw in result[:3]]
            traces[i]["steps"][31][4] = struct.unpack("<I", result[3])[0]
        self.assertEqual(len(list(readout.checks(traces))), 11)
        traces[7]["steps"][30][10] = runner.sha(b"different optimizer")
        self.assertEqual(len(list(readout.checks(traces))), 9)


if __name__ == "__main__":
    unittest.main()
