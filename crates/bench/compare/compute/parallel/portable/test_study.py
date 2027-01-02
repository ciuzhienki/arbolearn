"""Exercise the graph, accounting, clock diagnostics, and registration checks."""

import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import study as s


class Portable(unittest.TestCase):
    def test_end(self):
        moves = s.pos.walk((0x810000000, 0x1008000000, 0, 0))
        self.assertEqual(list(moves), [19, 26, 37, 44])
        self.assertEqual(moves[19], (1 << 36, 0x818080000, 1, 0))
        # A full board still owes both passes.
        self.assertEqual(s.pos.closure([(1, s.pos.FULL ^ 1, 0, 0)]), 3)

    def test_models(self):
        roots, (tiny, large) = s.pos.positions(0)
        self.assertEqual((len(set(roots)), tiny, large), (64, 24, 1326))
        self.assertEqual(s.c.profile("sr", 0), s.c.profile("sp", 0))
        for menu, masks, starts, solved in (
            ("sr", 0, 1, 1),
            ("su", 0, 64, 64),
            ("sp", 0, 64, 64),
            ("mr", 1, 2, 64),
            ("qr", 64, 64, 64),
            ("zr", 64, 64, 64),
        ):
            a = s.c.account(menu, 32, 0, False)
            b = s.c.account(menu, 32, 0, True)
            self.assertEqual((a[4], a[-1]), (64, 2048))
            self.assertEqual((b[4], b[6], b[-1]), (masks, starts, 32 * solved))
        for menu in ("zr", "qr"):
            _, _, rows = s.pos.shape(menu, 0)
            _, legal, zero, visible = rows[0]
            self.assertEqual((legal ^ visible).bit_count(), 1)
            self.assertEqual(bool(visible & zero), menu == "qr")

    def test_keys(self):
        keys = {p: s.c.sha(p.encode()) for p in s.c.PANELS}
        jobs = s.derive(keys)
        self.assertEqual(len(jobs), 16)
        self.assertEqual(sum(o == "ba" for _, o in list(jobs)[::2]), 4)
        for p in s.c.PANELS:
            self.assertEqual(jobs[p, "ab"], jobs[p, "ba"])
            self.assertEqual(len(jobs[p, "ab"]), 12)
        with self.assertRaises(ValueError):
            s.derive(keys | {"a": keys["b"]})

    def test_additive(self):
        lines = ["header"]
        for name, b in s.c.GRID:
            for p in s.c.PANELS:
                lines.extend(
                    [
                        f"{name} {b} {p} ab 110 9 80 64",
                        f"{name} {b} {p} ba 10 109 72 56",
                    ]
                )
        row = s.diagnostics("\n".join(lines).encode()).splitlines()[1].split()
        self.assertAlmostEqual(float(row[2]), 118 / 120)
        self.assertEqual((int(row[3]), int(row[4])), (1, 2))

    def test_archive(self):
        keys = {p: s.c.sha(p.encode()) for p in s.c.PANELS}
        jobs = s.derive(keys)
        for mode, expected in (
            ("pass", "1 1 1 1"),
            ("distinct", "1 1 0 0"),
            ("drift", "0 0 1 0"),
        ):
            with (
                self.subTest(mode=mode),
                TemporaryDirectory() as tmp,
                patch.object(s, "HERE", Path(tmp)),
                patch.object(s.c, "HERE", Path(tmp)),
                patch.object(s.c, "sources", return_value=b"trial"),
                patch.object(s.capture, "verify_build"),
            ):
                root = Path(tmp)
                folder = root / "records"
                folder.mkdir()
                file = root / "keys"
                s.c.dump(file, keys)
                s.c.dump(root / "commitments.json", s.c.commitment(keys))
                s.c.dump(root / "binaries.json", {})
                (root / "source.sha256").write_bytes(b"trial")
                s.c.dump(root / "started.json", s.capture.stamp())
                host = {
                    "os": "Linux",
                    "python": "3.11",
                    "processor": "mock",
                    "architecture": "aarch64",
                    "logical_cpu": 0,
                    "nice": 15,
                    "load_start": 0,
                    "load_end": 0,
                }
                meta = {
                    "host": host,
                    "source": s.c.sha(b"trial"),
                    "build": {},
                    "checks": [],
                    "jobs": [],
                    "elapsed_ns": 0,
                }

                def clock(order, request, output, meta=meta):
                    start = meta["elapsed_ns"]
                    meta["elapsed_ns"] += 10**7
                    return {
                        "start": start,
                        "end": meta["elapsed_ns"],
                        "cpu_ns": 10**6,
                        "pair": order,
                        "request": s.c.sha(request),
                        "output": s.c.sha(output),
                    }

                for order in s.c.ORDERS:
                    meta["checks"].append(clock(order, b"", s.capture.CHECK))
                for (panel, order), cells in jobs.items():
                    data = []
                    for cell in cells:
                        name, b, seed, _, pattern = cell
                        gain = name in {"sr", "sp"} or (
                            name == "su" and b == 2 and mode != "distinct"
                        )
                        cost = {"a": 100, "b": 80 if gain else 100}
                        times = [cost[arm] for arm in order]
                        for i in range(2):
                            rev = (pattern ^ i) & 1
                            t = [
                                cost[order[(x == "Y") ^ rev]]
                                for x in "XXYYXXXXXYYYYYYXXY"
                            ]
                            if name == "zr" and mode == "drift":
                                t[6] *= 2
                            times.extend(t)
                        data.append(
                            " ".join(
                                map(
                                    str,
                                    (
                                        *cell,
                                        *s.c.profile(name, seed),
                                        "a" * 16,
                                        "b" * 16,
                                        *times,
                                    ),
                                )
                            )
                        )
                    raw = ("\n".join(data) + "\n").encode()
                    (folder / f"{panel}-{order}.txt.gz").write_bytes(gzip.compress(raw))
                    meta["jobs"].append(
                        clock(order, s.c.request(cells), raw) | {"panel": panel}
                    )
                with self.assertRaises(ValueError):
                    s.finish(folder, file)
                self.assertFalse((root / "reveals.json").exists())
                self.assertFalse((root / "records.sha256").exists())
                s.c.dump(folder / "runtime.json", meta)
                tables = s.finish(folder, file)
                self.assertEqual(tables, s.audit(folder))
                self.assertEqual(
                    tables["confirmation.tsv"].decode().splitlines()[1].split(),
                    expected.split(),
                )
                with self.assertRaises(ValueError):
                    s.finish(folder, file)


if __name__ == "__main__":
    unittest.main()
