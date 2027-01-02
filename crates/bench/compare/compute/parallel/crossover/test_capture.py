"""Check library identities and process accounting without a driver or archive."""

import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import capture as c
import panels as p
import review


def fixtures(work):
    libs = {}
    for name, lib in zip(
        c.LIBRARIES, ("core", "device_control", "arbolearn_device"), strict=True
    ):
        for variant in "-" if name == "arbolearn" else "ab":
            path = work / variant / f"lib{lib}.rlib"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes((variant + lib).encode())
            libs[name, variant] = path
    for arm in p.ARMS:
        for family in p.FAMILIES:
            folder = work / (arm if family == "games" else f"holes-{arm}")
            folder.mkdir()
            (folder / "worker").write_bytes((family + arm).encode())
        args = []
        for name, role in zip(c.LIBRARIES, "-" + arm, strict=True):
            args += ["--extern", f"{name}={libs[name, role]}"]
        rsp = work / arm / f"{c.RESPONSES[arm]}.rsp"
        rsp.write_text("\n".join(args) + "\n")
        rsp.with_suffix(".json").write_bytes(
            c.sidecar(c.build.record(args, arm.upper()))
        )


class TestCapture(unittest.TestCase):
    def test_library_roles(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            fixtures(work)
            _, build = c.inventory(work)
            pair = build["pairs"]["bb"]
            pair["libraries"]["device_variant"] = build["pairs"]["aa"]["libraries"][
                "device_variant"
            ]
            pair["sha256"] = p.sha(c.sidecar(pair))
            with self.assertRaisesRegex(ValueError, "crossed"):
                c.check_build(build)
            (work / "b" / "libdevice_control.rlib").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "pair"):
                c.inventory(work)

    def test_capture_and_archive(self):
        board = {"name": "Mock", "driver_version": "1", "memory.total": "64"}
        samples = b"clock example 0 0 0 A 1\n"
        keys = [f"{i:064x}" for i in range(4)]
        mock = SimpleNamespace(analyze=lambda _, outputs: tuple(outputs))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(p, "HERE", Path(folder)),
            patch.object(p, "sources", return_value=b"synthetic sources"),
            patch.object(c.secrets, "token_hex", side_effect=keys),
            patch.object(p, "board", return_value=board),
            patch.object(p, "worker", return_value=(samples, 1)) as run,
            patch.dict(sys.modules, results=mock),
        ):
            key = p.HERE / "private"
            target = p.HERE / "records"
            fixtures(p.HERE)
            c.freeze(key, p.HERE)
            c.collect(
                SimpleNamespace(work=p.HERE, keys=key, record=True, output=target)
            )
            groups = c.schedule(p.load(key))
            self.assertEqual(run.call_count, 32)
            self.assertEqual(review.verify(target), tuple(groups))
            self.assertEqual(review.verify(target, fresh=True), tuple(groups))
            for job, call in zip(groups, run.call_args_list, strict=True):
                family, _, arm = job
                program = arm if family == "games" else f"holes-{arm}"
                self.assertEqual(
                    call.args, ([p.HERE / program / "worker"], p.requests(groups[job]))
                )
            runtime = p.load(target / "runtime.json")
            for field, bad in (
                ("start_ns", 0),
                ("worker_ns", 0),
                ("name", "bad"),
                ("output", "0" * 64),
            ):
                changed = deepcopy(runtime)
                changed["runs"][1][field] = bad
                with self.assertRaises(ValueError):
                    review.unpack(target, groups, changed)
            runtime["build"]["workers"]["holes-bb"] = "0" * 64
            review.validate(runtime, p.sources(), p.load(key), False)
            with self.assertRaisesRegex(ValueError, "registered"):
                review.validate(runtime, p.sources(), p.load(key), True)
            (target / "games-a-ab.txt.gz").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                review.verify(target)

    def test_budget(self):
        row = b"cell key params 123 1 2 3 4 5 6 a b c\nclock key 0 0 0 A 7\n"
        self.assertEqual(review.measured(row), 28)


if __name__ == "__main__":
    unittest.main()
