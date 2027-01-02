"""Offline checks on generated clocks and structural controls."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import build
import capture
import cases as c
import results
import review


def public():
    return {p: bytes([i]) * 32 for i, p in enumerate(c.PANELS)}


def make_jobs():
    keys = {p: k.hex() for p, k in public().items()}
    jobs = c.derive(keys)
    payload = {}
    for (panel, pair), cells in jobs.items():
        lines = []
        for item in cells:
            name, _, seed, r, bits = item
            shape, n = c.profile(name, seed)
            speed = 80 if name in {"sr", "su"} else 100
            cost = {"a": 100, "b": speed}
            times = [cost[key] for key in pair]
            for j in range(r):
                # Guard calls must affect the bill without affecting either ratio.
                order = pair[::-1] if (bits >> (j // 2) ^ j) & 1 else pair
                x, y = order
                for a, other in ((x, y), (y, x)):
                    times.append(1777)
                    if a == x:
                        times.extend(cost[k] for k in [a, other, other, a] + [a] * 4)
                    else:
                        times.extend(cost[k] for k in [a] * 4 + [a, other, other, a])
            lines.append(
                " ".join(map(str, (*item, shape, n, "a" * 16, "b" * 16, *times)))
            )
        payload[panel, pair] = ("\n".join(lines) + "\n").encode()
    return keys, jobs, payload


class Checks(unittest.TestCase):
    def test_accounting(self):
        self.assertEqual(
            c.account("sr", 2, 11, False)[4:], (64, 1536, 64, 0, 0, 2048, 64, 128)
        )
        self.assertEqual(c.account("sr", 2, 11, True)[4:], (0, 0, 2, 1, 2, 0, 2, 4))
        self.assertEqual(
            c.account("mr", 2, 11, True)[4:], (1, 25, 3, 0, 0, 2048, 64, 128)
        )
        self.assertEqual(c.account("sp", 2, 11, True)[4:], (0, 0, 64, 1, 2, 0, 64, 128))
        self.assertEqual(c.account("du", 2, 11, True)[3:6], (2048, 64, 64))
        self.assertEqual(c.profile("sr", 11), ("379d62c7b0162725", 64 * 134))
        self.assertEqual(c.profile("su", 11), ("2daa05b169faa61d", 64 * 134))
        self.assertEqual(c.profile("sr", 11), c.profile("sp", 11))
        self.assertEqual(c.profile("su", 11), c.profile("sl", 11))
        self.assertEqual(c.account("sl", 2, 11, True)[7:10], (0, 0, 0))
        self.assertEqual(c.account("su", 2, 11, True)[7:10], (1, 64, 0))

    def test_swap_order(self):
        keys, jobs, payload = make_jobs()
        self.assertEqual(sum(pair == "ab" for _, pair in list(jobs)[::2]), 4)
        for job, cells in jobs.items():
            group = results.parse(cells, payload[job], job[1])
            row = group["sr", 32]
            self.assertEqual(row.warm, (800, 640))
            self.assertEqual(row.first, (100, 80))
            self.assertEqual((row.control(0), row.control(1)), (1, 1))
        report = results.analyze(keys, payload)["decision.tsv"].splitlines()[1].split()
        self.assertEqual(report, b"34 34 34 34 0 4 1 1 1 9704480 9029920".split())
        key = next(iter(payload))
        payload[key] = payload[key].replace(b"a" * 16, b"c" * 16, 1)
        with self.assertRaisesRegex(ValueError, "changed across processes"):
            results.analyze(keys, payload)

    def test_bad_times(self):
        _, jobs, payload = make_jobs()
        key = next(iter(jobs))
        cells = jobs[key]
        first, rest = payload[key].split(b"\n", 1)
        fields = first.split()
        for i, value in ((5, b"0123456789abcdef"), (6, b"7"), (9, b"0"), (15, b"-1")):
            altered = fields.copy()
            altered[i] = value
            with self.assertRaises(ValueError):
                results.parse(cells, b" ".join(altered) + b"\n" + rest, key[1])
        with self.assertRaises(ValueError):
            results.parse(cells, rest, key[1])

    def test_limits(self):
        def row(t, drift=1):
            return results.Trial(
                "", "", "", (100, 100), (100, t), (drift, 1), (1, 1), 1
            )

        def decide(rows):
            return results.classify(("su", 2), [rows, [row(90)] * 8])

        self.assertEqual(decide([row(90)] * 8)[-1], 1)
        self.assertEqual(decide([row(91)] * 8)[-1], 0)
        self.assertEqual(decide([row(90, 2)] * 8)[-1], 0)
        self.assertEqual(decide([row(90)] * 6 + [row(100)] * 2)[-1], 0)
        self.assertEqual(decide([row(106)] * 8)[-5], 0)
        self.assertEqual(results.classify(("fu", 2), [[row(80)] * 8] * 2)[-1], 0)

        self.assertEqual(results.classify(("su", 2), [[row(106)] * 8] * 2)[-3], 1)

        def position(a, b):
            return results.classify(
                ("su", 2), [[row(99)._replace(first=v)] * 8 for v in (a, b)]
            )

        self.assertEqual(position((130, 100), (100, 130))[-4], 1)
        self.assertEqual(position((100, 120), (100, 120))[-4], 1)
        self.assertEqual(position((100, 121), (100, 120))[-4], 0)

    def test_partial(self):
        with TemporaryDirectory() as tmp, patch.object(c, "HERE", Path(tmp)):
            out = Path(tmp) / "failure"
            out.mkdir()

            def fails(*args, stdout, stderr, **kwargs):
                stdout.write(b"first valid line\n")
                stderr.write(b"worker failed\n")
                raise subprocess.CalledProcessError(17, "fake")

            with (
                patch.object(subprocess, "run", side_effect=fails),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                capture.launch(out, "ab", "--panel", b"", 0, out)
            self.assertEqual(
                (out / "partial.stdout").read_bytes(), b"first valid line\n"
            )
            self.assertEqual((out / "partial.stderr").read_bytes(), b"worker failed\n")

    def test_archive(self):
        keys, jobs, payload = make_jobs()
        with (
            TemporaryDirectory() as tmp,
            patch.object(c, "HERE", Path(tmp)),
            patch.object(c, "sources", return_value=b"x"),
        ):
            folder = c.HERE / "records"
            c.dump(c.HERE / "test.keys", keys)
            c.dump(c.HERE / "commitments.json", c.commitment(keys))
            (c.HERE / "source.sha256").write_bytes(b"x")
            host = {
                "python": "3.11",
                "architecture": "CPU",
                "processor": "demo",
                "os": "Linux",
                "logical_cpu": 0,
                "nice": 0,
                "load_start": 0,
                "load_end": 0,
            }
            tag = {
                "toolchain": ["rustc 1.91", "host: host"],
                "flags": [
                    "--edition=2024",
                    "--target=host",
                    "-Copt-level=3",
                    "-Ccodegen-units=1",
                    "-Cdebuginfo=0",
                ],
                "images": [build.BEFORE, build.AFTER],
                "core": "0" * 64,
                "features": [build.CORE, list(build.FEATURES)],
                "client": build.client(),
                "libraries": {"a": "1" * 64, "b": "2" * 64},
                "ab": "3" * 64,
                "ba": "4" * 64,
            }
            c.dump(c.HERE / "binaries.json", tag)
            expected = iter(payload.items())

            def mock_launch(work, pair, mode, request, origin, out):
                if mode == "--check":
                    raw = capture.CHECK
                else:
                    job, raw = next(expected)
                    self.assertEqual(job[1], pair)
                    self.assertEqual(request, c.request(jobs[job]))
                at = capture.time.monotonic_ns() - origin
                (out / "partial.stdout").write_bytes(raw)
                (out / "partial.stderr").touch()
                return raw, {
                    "pair": pair,
                    "request": c.sha(request),
                    "output": c.sha(raw),
                    "start": at,
                    "end": at + 10**7,
                    "cpu_ns": 10**6,
                }

            with (
                patch.object(capture, "time") as clock,
                patch.object(capture, "launch", side_effect=mock_launch),
                patch.object(capture, "inventory", return_value=tag),
                patch.object(capture, "host", return_value=host),
            ):
                clock.monotonic_ns.side_effect = range(0, 10**10, 10**8)
                capture.run(c.HERE, folder, True, c.HERE / "test.keys")
            meta = c.load(folder / "runtime.json")
            result = results.analyze(keys, payload)
            (c.HERE / "checks.tsv").write_bytes(result["checks.tsv"])
            result["runtime.tsv"] = review.timing(meta)
            self.assertEqual(review.review(folder), result)
            self.assertEqual(review.review(folder, fresh=True), result)
            (c.HERE / "checks.tsv").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                review.review(folder, fresh=True)
            meta["jobs"][1]["start"] = 0
            with self.assertRaisesRegex(ValueError, "overlap"):
                review.history(folder, meta, jobs)
            (folder / "a-ab.txt.gz").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                review.review(folder)
            for file in ("reveals.json", "records.sha256"):
                (c.HERE / file).unlink()
            with self.assertRaisesRegex(ValueError, "already registered"):
                capture.run(c.HERE, folder, True, c.HERE / "test.keys")


if __name__ == "__main__":
    unittest.main()
