"""Exercise the complete protocol with synthetic process output and no device."""

import gzip
import json
import subprocess
import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction
from itertools import count, pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import build
import capture
import panels as p
import results as r
import review
from crossover.test_crossover import fake

KEYS = {panel: p.sha(panel.encode()) for panel in p.PANELS}
BOARD = {"name": "test", "driver_version": "test", "memory.total": "1"}
SUMMARY = (
    b'arms agree on 308 cases, 6468 roots. Fields ["action", "visits", "value", "improved", '
    b'"policy_value", "qvalues"] totals [6468, 94080, 12936, 94080, 12936, 188160]\n'
)
ZERO = SUMMARY + b"CPU vs CUDA bit differences [0, 0, 0, 0, 0, 0]\n"
DIFF = (
    b"cross 2 default f32=false value 1\ncross 33 cap2 f32=true qvalues 7\n"
    + SUMMARY
    + b"CPU vs CUDA bit differences [0, 0, 1, 0, 0, 7]\n"
)


def fixture(folder):
    core = folder / "libcore.rlib"
    core.write_bytes(b"test")
    aa = ["--extern", f"arbolearn={core}"]
    candidate = {}
    for label in "ab":
        dest = folder / label
        dest.mkdir()
        for key, crate in build.CRATES.items():
            lib = dest / f"lib{crate}.rlib"
            lib.write_bytes((label + crate).encode())
            if label == "a":
                aa.extend(["--extern", f"{key}={lib}"])
            else:
                candidate[key] = lib
    for arm, name in build.RESPONSES.items():
        path = folder / arm / f"{name}.rsp"
        path.parent.mkdir()
        lines = build.responses(aa, candidate, arm)
        path.write_text("\n".join(lines) + "\n")
        path.with_suffix(".json").write_bytes(
            capture.prior.sidecar(build.record(lines, arm, True))
        )
        (path.parent / "worker").write_bytes(arm.encode())
        if arm in r.PROBES:
            (path.parent / "probe").write_bytes(("probe" + arm).encode())
    p.dump(
        folder / "toolchain.json",
        {
            "rustc": "rustc test",
            "binary": build.BIN_FLAGS,
            "library": build.LIB_FLAGS,
            "common": [
                "--edition=2024",
                "--target=test",
                '--cfg=feature="cuda"',
                "-Copt-level=3",
                "-Cdebuginfo=0",
                "-Ccodegen-units=1",
            ],
        },
    )


class Design(unittest.TestCase):
    def test_schedule(self):
        jobs = p.derive(KEYS)
        self.assertEqual((len(jobs), {len(v) for v in jobs.values()}), (16, {24}))
        square = [[arm for _, m, arm in jobs if m == panel] for panel in p.PANELS]
        for column in zip(*square, strict=True):
            self.assertEqual(set(column), set(p.ARMS))
        self.assertEqual(len({pair for row in square for pair in pairwise(row)}), 12)
        expected = {("tag", 4), ("stations", 32)}
        configs = list(p.configurations("games"))
        self.assertEqual(sum(map(r.eligible, configs)), 18)
        self.assertEqual(
            {c for c in configs if not r.eligible(c)},
            {(l, w, 128, 64, m) for l, w in expected for m in ("D16", "G16", "T2")},
        )
        maps = set()
        for panel in p.PANELS:
            arms = [jobs["games", panel, a] for a in p.ARMS]
            self.assertTrue(all(p.requests(v) == p.requests(arms[0]) for v in arms))
            for layout, width in expected:
                seed = int(
                    "79"
                    + p.prior.derive_digest(
                        KEYS[panel], f"prefix/map/{layout}/{width}"
                    )[:6],
                    16,
                )
                self.assertEqual(
                    {v[3] for v in arms[0].values() if v[0] == width}, {seed}
                )
                maps.add(seed)
            for *_, word in arms[0].values():
                self.assertTrue(
                    all(((word >> j) & 3) in (1, 2) for j in range(1, 17, 2))
                )
        self.assertEqual(len(maps), 8)
        cells = [c for group in jobs.values() for c in group.values()]
        self.assertEqual(len(cells) * 64, 24576)
        self.assertEqual(sum(c[2] for c in cells) * 72, 7969536)
        self.assertEqual(sum(c[1] * c[2] for c in cells) * 72, 658796544)
        with self.assertRaises(ValueError):
            p.derive(KEYS | {"d": KEYS["a"]})

    def test_probe(self):
        self.assertEqual(sum(row[2] for row in r.probe(ZERO)), 408660)
        diff = {row[:2]: row[3] for row in r.probe(DIFF) if row[3]}
        self.assertEqual(diff, {("f64", "value"): 1, ("f32", "qvalues"): 7})
        for raw in (
            ZERO[:-1],
            SUMMARY,
            DIFF.replace(b"value 1", b"value 3"),
            DIFF.replace(b"cross 2 ", b"cross 6 "),
            DIFF.replace(b"value 1", b"value 43"),
            DIFF.replace(b"308 cases", b"307 cases"),
            DIFF.splitlines(keepends=True)[0] + DIFF,
        ):
            with self.assertRaises(ValueError):
                r.probe(raw)

    def test_joint_and_local(self):
        cases = [
            r.Check(
                *case,
                int(r.eligible(case)),
                0,
                1,
                0,
                int(r.eligible(case)),
                0.0,
                1.0,
                0,
                0,
            )
            for case in p.configurations("games")
        ]
        self.assertEqual(
            r.decisions(cases)[2], (384, 24, 18, 18, 0, 0, 0, 18, 9, 3, 0, 0, 1)
        )
        for veto in ({"control_flag": 1}, {"safe": 0}):
            rows, local, decision = r.decisions(
                [*cases[:-1], cases[-1]._replace(**veto)]
            )
            self.assertEqual((sum(v[-1] for v in local), decision[-1]), (9, 0))
            self.assertEqual(rows[-1][-2], int("control_flag" not in veto))
        split = [
            row._replace(
                accelerated=int(row.roots == (1 if row.layout == "tag" else 64))
            )
            if row.eligible
            else row
            for row in cases
        ]
        self.assertEqual(r.decisions(split)[2][-5:], (3, 0, 0, 0, 0))
        cases[0] = cases[0]._replace(control_flag=1)
        self.assertEqual(r.decisions(cases)[2][-6:], (17, 8, 2, 0, 0, 0))

    def test_bypass_warning_boundaries(self):
        def at(x, y):
            runs = {
                key: r.prior.Run((), (), [(x, y, 1, 1)] * 8)
                for key in p.configurations("games")
            }
            rows = r.process_rows({("a", "ba"): runs}, set())
            self.assertEqual(rows[0][-3:-1], (float(Fraction(x, y)), 0))
            return sum(row[-2] for row in rows)

        self.assertEqual([at(x, 100) for x in (97, 98, 102, 103)], [6, 0, 0, 6])

    def test_process_direction(self):
        case = next(p.configurations("games"))
        rows = {}
        for panel in p.PANELS:
            for arm in p.ARMS:
                times = [(40, 36)] * 7 + [(40, 400)]
                if arm == "ba":
                    times = [(y, x) for x, y in times]
                elif arm in ("aa", "bb"):
                    times = [(40, 40)] * 8
                rows[panel, arm] = r.prior.Run(
                    (1,) * 6, (), [(x, y, x // 4, y // 4) for x, y in times]
                )
        summary = {name: [] for name in ("ratios", "checks", "clocks", "setup")}
        r.prior.summarize(summary, case, rows)
        self.assertEqual(summary["checks"][0][5:10], (1, 0, 1, 0, 1))
        runs = {
            job: dict.fromkeys(p.configurations("games"), run)
            for job, run in rows.items()
        }
        flags = r.process_rows(runs, {case})
        self.assertEqual(sum(row[-1] for row in flags), 8)
        for row in flags[:16]:
            if row[6] in ("ab", "ba"):
                self.assertEqual(row[-3:], (2.0375, 0, 1))
            else:
                self.assertEqual(row[-3:], (1.0, 0, 0))

    def test_monitor(self):
        with patch.object(
            subprocess, "check_output", return_value="test, test, 1\n"
        ) as call:
            self.assertEqual(p.board(), BOARD)
        self.assertEqual(
            call.call_args.args[0],
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
        )
        with patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, b"data", b""),
        ) as run:
            self.assertEqual(p.worker(["worker"], b"input", 600)[0], b"data")
        run.assert_called_once_with(
            ["worker"], input=b"input", capture_output=True, check=True, timeout=600
        )

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder)
            _, identity = capture.inventory(folder)
            for key in ("toolchain", "probes", "pairs"):
                edited = deepcopy(identity)
                if key == "toolchain":
                    edited[key]["common"][2] = "unused"
                elif key == "probes":
                    edited[key]["ba"] = edited[key]["ab"]
                else:
                    pair = edited[key]["ba"]
                    pair["images"].reverse()
                    pair["sha256"] = p.sha(capture.prior.sidecar(pair))
                with self.assertRaises(ValueError):
                    capture.check_build(edited)
            (folder / "b/libdevice_control.rlib").write_bytes(b"different")
            with self.assertRaises(ValueError):
                capture.inventory(folder)


class Session(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.base = Path(folder)
        self.programs = self.base / "workers"
        self.programs.mkdir()
        fixture(self.programs)
        self.output = self.base / "records"
        keys = self.base / "keys"
        self.args = SimpleNamespace(
            work=self.programs, keys=keys, record=True, output=self.output
        )
        self.enterContext(patch.object(p, "HERE", self.base))
        self.enterContext(patch.object(p, "sources", return_value=b"synthetic"))
        self.enterContext(patch.object(p, "board", return_value=BOARD))
        self.enterContext(
            patch.object(capture.secrets, "token_hex", side_effect=list(KEYS.values()))
        )
        self.enterContext(
            patch.object(capture.time, "monotonic_ns", side_effect=count(0, 1_000_000))
        )
        capture.freeze(keys, self.programs)

    def test_archive(self):
        jobs = capture.schedule(KEYS)
        replies = [(DIFF, 1000)] * 2 + [
            (fake(job, cases), 500_000) for job, cases in jobs.items()
        ]
        with patch.object(p, "worker", side_effect=replies) as worker:
            capture.collect(self.args)
        self.assertEqual(worker.call_count, 18)
        inputs = [(self.programs / arm / "probe", b"") for arm in r.PROBES]
        inputs += [
            (self.programs / arm / "worker", p.requests(v))
            for (_, _, arm), v in jobs.items()
        ]
        self.assertEqual(
            [call.args for call in worker.call_args_list],
            [([prog], data) for prog, data in inputs],
        )
        tables = review.verify(self.output)
        with self.assertRaisesRegex(ValueError, "capture mode"):
            review.verify(self.output, fresh=True)
        self.check_replay(replies, tables)
        self.assertEqual(len(tables), 8)
        self.assertEqual(tables["decision.tsv"].splitlines()[-1].split()[-1], b"1")
        process = tables["process.tsv"].splitlines()[1:]
        self.assertEqual(len(process), 384)
        for line in process:
            fields = line.split()
            if fields[4] in {b"T4", b"T16"}:
                expected = {
                    b"ab": [b"3200", b"2240", b"F", b"0.7"],
                    b"ba": [b"2240", b"3200", b"R", b"0.7"],
                    b"aa": [b"3200", b"3200", b"U", b"1"],
                    b"bb": [b"2240", b"2240", b"V", b"1"],
                }
                self.assertEqual(fields[7:], [*expected[fields[6]], b"0", b"0"])
        runtime = p.load(self.output / "runtime.json")
        runtime["probes"][1]["end_ns"] = runtime["runs"][0]["start_ns"] + 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            review.probes(self.output, runtime)
        runtime["runs"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            review.prior.unpack(self.output, jobs, runtime)
        (self.base / "attempt.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "attempt"):
            review.verify(self.output)
        (self.output / "probe-ab.txt.gz").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            review.verify(self.output)

    def check_replay(self, replies, tables):
        replay = self.base / "replay"
        (self.programs / "ab/worker").write_bytes(b"rebuild")
        args = SimpleNamespace(
            work=self.programs, keys=None, record=False, output=replay
        )
        with patch.object(p, "worker", side_effect=replies):
            capture.collect(args)
        self.assertEqual(tables, review.verify(replay, fresh=True))
        with self.assertRaisesRegex(ValueError, "capture mode"):
            review.verify(replay)
        path = replay / "runtime.json"
        good = p.load(path)
        self.assertFalse(good["matches_registration"])
        for field in ("probes", "toolchain", "matches_registration"):
            bad = deepcopy(good)
            if field == "probes":
                bad["build"]["probes"]["ab"] = bad["build"]["probes"]["ba"]
            elif field == "toolchain":
                bad["build"][field]["common"][2] = "wrong"
            else:
                bad[field] = True
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                review.verify(replay, fresh=True)

    def test_stop_before_timing(self):
        with (
            patch.object(
                p, "worker", side_effect=[(ZERO, 1000), (DIFF, 1000)]
            ) as worker,
            self.assertRaisesRegex(ValueError, "order dependence"),
        ):
            capture.collect(self.args)
        self.assertEqual(worker.call_count, 2)
        self.assertFalse((self.base / "reveals.json").exists())
        self.assertEqual(p.load(self.output / "incomplete.json")["runs"], [])
        self.args.output = self.base / "try-again"
        with self.assertRaisesRegex(ValueError, "attempt.json"):
            capture.collect(self.args)
        self.assertFalse(self.args.output.exists())

    def test_stop_on_worker_exit(self):
        error = subprocess.CalledProcessError(
            101,
            [self.programs / "ab/worker"],
            output=b"partial output",
            stderr=b"panic",
        )
        with (
            patch.object(
                p, "worker", side_effect=[(ZERO, 1000), (ZERO, 1000), error]
            ) as worker,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            capture.collect(self.args)
        self.assertEqual(worker.call_count, 3)
        self.assertTrue((self.output / "partial.txt.gz").is_file())
        self.assertFalse((self.base / "records.sha256").exists())
        fault = p.load(self.output / "incomplete.json")["failure"]
        self.assertEqual(fault["returncode"], 101)
        self.assertNotIn(str(self.programs), fault["message"])
        self.assertEqual(
            gzip.decompress((self.output / "partial.stderr.txt.gz").read_bytes()),
            b"panic",
        )

    def test_timeout(self):
        error = subprocess.TimeoutExpired(
            ["probe"], 600, output=b"partial", stderr=b"trace"
        )
        with (
            patch.object(p, "worker", side_effect=error),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            capture.collect(self.args)
        fault = p.load(self.output / "incomplete.json")["failure"]
        self.assertEqual((fault["name"], fault["timeout_s"]), ("probe-ab", 600))
        self.assertEqual(
            gzip.decompress((self.output / "partial.stderr.txt.gz").read_bytes()),
            b"trace",
        )

    def test_changed_report(self):
        jobs = list(capture.schedule(KEYS).items())[:2]
        replies = [(ZERO, 1000)] * 2 + [
            (fake(*jobs[0]), 500000),
            (fake(*jobs[1]).replace(b"9" * 16, b"8" * 16, 1), 500000),
        ]
        with (
            patch.object(p, "worker", side_effect=replies),
            self.assertRaisesRegex(ValueError, "changed report"),
        ):
            capture.collect(self.args)
        self.assertEqual(
            p.load(self.output / "incomplete.json")["failure"]["message"],
            "changed report",
        )

    def test_post_check(self):
        job, cases = next(iter(capture.schedule(KEYS).items()))
        with (
            patch.object(capture, "schedule", return_value={job: cases}),
            patch.object(
                p,
                "worker",
                side_effect=[(ZERO, 1000), (ZERO, 1000), (fake(job, cases), 500000)],
            ),
            patch.object(p, "board", side_effect=[BOARD, BOARD | {"name": "other"}]),
            self.assertRaisesRegex(ValueError, "device"),
        ):
            capture.collect(self.args)
        fault = p.load(self.output / "incomplete.json")["failure"]
        self.assertEqual(fault["name"], "post-check")
        self.assertFalse((self.base / "reveals.json").exists())


if __name__ == "__main__":
    unittest.main()
