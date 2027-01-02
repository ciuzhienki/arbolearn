"""Exercise the journal, clocks, failure controls, and gates with synthetic data."""

import hashlib
import sys
import tempfile
import time
import unittest
from pathlib import Path

import capture
import decode
import panels as p
import results
import review


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def item(job, start):
    n, w, h = job.n, job.w, job.h
    s = n + 2 * (h - 1) + 1
    a = n * w + 8 * (h - 1)
    gpu = job.method in p.GPU
    direct = job.method in p.DIRECT
    count = len(job.roles)
    split = job.variant == "split"
    if split:
        step = (n + 3) // 4
        layers = [
            (min(step, n - i), min(step, n - i) * w) for i in range(0, n, step)
        ] + [(1, 4)] * (2 * h - 2)
    else:
        layers = [(n, n * w)] + [(2, 8)] * (h - 1)
    layers.append((1, 0))
    pattern = "/".join(f"{x},{y}" for x, y in layers)
    separate = job.method.startswith("sep")
    passes = count if separate else 1
    calls = 1 + passes * len(layers) if gpu else 0
    solve = (140 if separate else 100) if split else (120 if separate else 100)
    pay = 0 if direct else 1
    task = 1 if gpu else 0
    dims = (0, 0, 0)
    if gpu:
        bits = 4 if job.method.endswith("32") else 8
        dims = p.arrays(s, a, 2 * a, n, bits, count)
    buf = []

    def emit(*row):
        buf.append("\t".join(map(str, row)) + "\n")

    emit("setup", 1, pay, pay, task, 1, task, *dims, calls)
    for i in range(10):
        emit(
            "call",
            i,
            solve + 10,
            solve,
            5,
            task,
            1,
            int(i in (0, 9)),
            0,
            int(i > 0),
            calls,
        )
    emit("write", 1, 1, 1)
    actions = a - n * w + 3 * n if job.method == "points" else count * a
    emit("shape", s, a, 2 * a, actions, 2 * actions, pattern)
    for role in job.roles:
        if not direct:
            emit("stat", role, *([0] * 21))
        for i in range(min(8, n)):
            emit("sample", role, i, *([0] * 8))
    emit("audit", 5)
    raw = "".join(buf)
    work = {"states": s, "slots": a, "outcomes": 2 * a, "layers": pattern}
    files = {}
    for name, size in decode.expected_files(job, work).items():
        key = job[:-1] if name == "input.bin" else job[:-2]
        files[name] = {
            "size": size,
            "hash_ns": 2,
            "sha256": digest(p.dump([name, *key])),
        }
    process = {
        "start_ns": start,
        "end_ns": start + 5000,
        "cpu_ns": 4000,
        "rss_kib": 1,
        "exit": 0,
        "stdout_sha256": digest(raw),
        "stderr_sha256": digest(""),
    }
    return {"job": list(job), "raw": raw, "files": files, "process": process}


class Screen(unittest.TestCase):
    def test_complete_and_adverse_interaction(self):
        jobs = p.jobs()
        self.assertEqual(len(set(jobs)), 446)
        self.assertEqual(sum(j.method in p.GPU for j in jobs), 270)
        self.assertEqual(len(p.cases()), 22)
        self.assertTrue(all(p.fits(*case[:3]) for case in p.cases()))
        self.assertFalse(p.fits(1 << 22, 257, 8))
        lock = {"sources": p.sources(), "plan": digest(p.dump(jobs)), "processes": 446}
        machine = {
            "machine": "sim",
            "cpu": "",
            "cpu_index": 0,
            "monitor_index": 1,
            "nice": 15,
            "gpu": "",
            "python": "",
            "shared_cache": True,
            "cache_disabled": False,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture.write(
                root / "header.json",
                {
                    "machine": machine,
                    "lock": lock,
                    "limits": [p.LIMIT, p.TIMEOUT, 2 * p.GIB, 3 * p.GIB],
                },
            )
            with (root / "jobs.jsonl").open("x") as f:
                for i, j in enumerate(jobs):
                    capture.append(f, {"begin": i, "job": list(j)})
                    capture.append(f, item(j, i * 10000))
            capture.write(
                root / "footer.json",
                {
                    "jobs_sha256": p.sha(root / "jobs.jsonl"),
                    "elapsed_ns": len(jobs) * 10000,
                    "samples": [[0, 8, 0]],
                    "finished": len(jobs),
                },
            )
            rows = review.inspect(root, lock)
            self.assertEqual(results.analyze(rows)["gates.tsv"].count(b"candidate"), 2)
            (root / "failed.json").touch()
            with self.assertRaisesRegex(ValueError, "failure"):
                review.inspect(root, lock)
        first = p.Job(p.KEYS[0], *p.PRIMARY[0], "split", "sep64")
        for method, v in [("sep64", 240), ("joint64", 200)]:
            rows[first._replace(method=method)]["timing"]["solve_ns"] = v
        evidence, verdict = results.gates(rows)
        self.assertEqual(evidence[0]["split_ratio_of_ratios"], 1)
        self.assertEqual(verdict[0]["screen"], "unresolved")
        for key in p.KEYS:
            rows[first._replace(key=key, method="joint64", variant="base")]["timing"][
                "service_ns"
            ] = 130
        self.assertEqual(results.gates(rows)[1][0]["screen"], "no_signal")

    def test_incomplete_calls(self):
        job = p.jobs()[0]
        data = item(job, 0)
        lines = data["raw"].splitlines(keepends=True)
        for i, k, v in [
            (2, -1, 1),
            (2, -2, 0),
            (2, 3, 1 << 64),
            (0, 7, 0),
            (10, 7, 0),
            (9, 1, 7),
        ]:
            changed = lines[i].rstrip().split("\t")
            changed[k] = str(v)
            raw = data["raw"].replace(lines[i], "\t".join(changed) + "\n")
            with self.subTest(call=i, field=k), self.assertRaises(ValueError):
                decode.parse(job, raw)
        for target in ("stat\tmax", "sample\tmax\t0", "audit"):
            with self.assertRaises(ValueError):
                decode.parse(job, "".join(x for x in lines if not x.startswith(target)))

    def test_process_and_bytes(self):
        j = p.jobs()[0]
        for key, v in [
            ("exit", 1),
            ("rss_kib", 2 * 1024**2),
            ("stderr_sha256", "0" * 64),
        ]:
            data = item(j, 7)
            data["process"][key] = v
            with self.assertRaises(ValueError):
                review.validate_record(j, data, 7)
        with self.assertRaisesRegex(ValueError, "overlap"):
            review.validate_record(j, item(j, 7), 8)
        data = item(j, 7)
        del data["files"]["prior.full"]
        with self.assertRaisesRegex(ValueError, "missing output"):
            review.validate_record(j, data, 0)
        a, b = p.jobs()[:2]
        rows = {job: review.validate_record(job, item(job, 0), 0) for job in (a, b)}
        review.cross(rows)
        rows[b]["files"]["max.full"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "mismatch"):
            review.cross(rows)

    def test_uneven_split(self):
        job = p.Job(p.DEV, 7, 65, 3, "split", "joint64")
        self.assertTrue(
            review.validate_record(job, item(job, 0), 0)["work"]["layers"].startswith(
                "2,130/2,130/2,130/1,65/"
            )
        )

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux supervisor")
    def test_early_stops(self):
        def fail():
            raise ValueError("monitor failed")

        for poll, budget, error in (
            (fail, 10**9, ValueError),
            (lambda: None, 0, TimeoutError),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                t = time.monotonic_ns()
                diagnostic = {}
                with self.assertRaises(error):
                    capture.supervise(
                        [sys.executable, "-BS", "-c", "import time;time.sleep(10)"],
                        Path(tmp),
                        t,
                        t + budget,
                        poll,
                        diagnostic,
                    )
                self.assertNotEqual(diagnostic["exit"], 0)
                self.assertGreater(diagnostic["end_ns"], diagnostic["start_ns"])
                self.assertEqual(diagnostic["stderr_sha256"], digest(""))

    def test_readout_cap(self):
        job = p.jobs()[0]
        raw = item(job, 0)["raw"]
        for gap in ("1e-12", "1e-6"):
            lines = raw.splitlines(keepends=True)
            i = next(
                k for k, line in enumerate(lines) if line.startswith("stat\tprior")
            )
            words = lines[i].rstrip().split("\t")
            words[11:17] = ["1", "1", "0", "1", gap, gap]
            lines[i] = "\t".join(words) + "\n"
            line = lines[i + 1].rstrip().split("\t")
            line[-2] = gap
            lines[i + 1] = "\t".join(line) + "\n"
            if gap == "1e-12":
                decode.parse(job, "".join(lines))
            else:
                with self.assertRaisesRegex(ValueError, "probability gap"):
                    decode.parse(job, "".join(lines))

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "input.bin"
            path.write_bytes(b"rows")
            outputs = {"input.bin": {"size": 4, "sha256": digest("rows")}}
            rows = {p.jobs()[0]: {"files": outputs}}
            review.verify_rebuilt(rows, 0, folder)
            path.write_bytes(b"rowx")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                review.verify_rebuilt(rows, 0, folder)

    def test_break_even(self):
        def cost(c, t):
            return {
                "timing": {"cold_ns": c, "setup_ns": 1, "warm_ns": 2, "service_ns": t}
            }

        self.assertEqual(results.catches_up(cost(11, 4), cost(2, 6)), "from_8")
        self.assertEqual(results.catches_up(cost(2, 4), cost(2, 6)), "from_3")
        self.assertEqual(results.catches_up(cost(3, 7), cost(2, 6)), "never")
        self.assertEqual(results.catches_up(cost(10, 7), cost(100, 6)), "through_93")


if __name__ == "__main__":
    unittest.main()
