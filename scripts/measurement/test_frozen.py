"""Keep file-specific style exceptions tied to the measured study inputs."""

import hashlib
import re
import tomllib
import unittest
from pathlib import Path

from .catalog import MANIFEST, MOVED, current, datasets
from .relocation import measured, revisions

ROOT = Path(__file__).resolve().parents[2]
STUDIES = Path("bench/compare/compute")
PRESERVED = "# Byte-exact study inputs."
# These files have frozen fingerprints outside the shared collector inventories.
DOCUMENTS = {
    "history/spline/protocol.md": "ad1f4cb5c77b56e8a1d54d0cde7cd5a7de0990cefbafbb8521a8c4f2302f5a35",
    "parallel/brackets/protocol.md": "d6975f94d9f7228d72ea223e51c779b270f0ad530a48933b0394fc79c8a8f61f",
    "parallel/curvature/protocol.md": "421f4f4033ee9c40d5b7b96d71c37a3fcbc9ff1e30454309e75db158a18eb465",
    "parallel/costfloor/plan.md": "5e602761411a42c1991c59ad73fdc14f79e9262715f37122ea690875afbf6a3a",
    "parallel/majority/protocol.md": "31712a86a952c01ae00f21a6a61a23720d05d6140e55ca3edd123233264fa309",
}
FILES = {
    "parallel/move": "test_review.py",
    "parallel/motion": "wire.py check.py forward.cu plan.txt",
    "history/slope": "analysis.py audit.py",
    "history/tangent": "analysis.py packets.py test_tangent.py",
    "parallel/bitwise": "solver.py",
    "parallel/blocks": (
        "host/layout.rs host/prepare.rs host/quality.rs "
        "kernel/cost.py kernel/engine.py kernel/test_plan.py"
    ),
    "parallel/forecast": "witness.py",
    "parallel/fronts": "metrics.py replay.py worker.rs",
    "parallel/gapnet": "main.rs",
    "parallel/horizons": "method.md collection.md paired.py shooting.rs",
    "parallel/neural": (
        "build.py device.rs device_kernel.rs inputs.py network.rs one.rs train.rs training.md"
    ),
    "parallel/quadratic": "ledger.py plant.py summary.py",
    "parallel/recursive": "rmcts.py",
    "parallel/segments": "kernel.rs main.rs",
    "parallel/waves": (
        "adapter.rs bounds.rs build.py costs.py flat.rs flat_test.rs gpu.rs smoke.rs "
        "world.rs world_test.rs"
    ),
    "system/repetition": "build.py protocol.md review.py",
    "width/precision": "power.txt",
    "width/switch": "calibration.txt",
}
# Some readers use a file from a different study. Name the inventory that fixes its bytes.
COLLECTORS = {
    "bitwise": "parallel/chains/serial.rs",
    "boards": "parallel/drawset/snis.py",
    "brackets": "parallel/temporal/solver.py",
    "cut": "width/cut/{cut.rs,test_cut.py}",
    "hostgraph": "parallel/hostgraph/{amendment.md,hostgraph.rs,protocol.md}",
    "resident": "parallel/resident/{ratios.py,trace.rs,worker.rs}",
    "routing": "parallel/routing/{records.py,test_routing.py,worker.rs}",
    "runs": "parallel/runs/{adapter.rs,development/protocol.txt,test_capture.py}",
    "sessions": (
        "parallel/sessions/{amendment.md,check.py,comparison.py,link.py,plan.py,protocol.md,worker.rs}"
    ),
    "tailbatch": (
        "parallel/tailbatch/{amendment.md,audit.py,collect_tail.py,protocol.md,tree.rs,verify.py,worker.rs}"
    ),
    "labels-code": "crates/burn/examples/distill.rs",
    "menus-code": "crates/device/src/planner/{decisions.rs,decisions/menus.rs}",
    "owned-code": "crates/burn/src/{_checkpoint.rs,_checkpoint/tests.rs,dqn/_tests/_checkpoint.rs}",
}


def expand(section):
    """Expand the innermost braces first and leave wildcards literal."""
    group = re.search(r"\{([^{}]+)\}", section)
    if not group:
        yield section
        return
    for item in group[1].split(","):
        yield from expand(section[: group.start()] + item + section[group.end() :])


def fingerprint(path):
    changes = revisions(lambda p: (ROOT / p).read_bytes()) if MOVED else {}
    if MOVED and path.suffix == ".txt":
        samples = datasets((ROOT / MANIFEST).read_bytes())["test-data"]
        for row in samples["files"]:
            if row["path"] == str(path):
                return row["sha256"]
    return measured(path, (ROOT / current(path)).read_bytes(), changes)


class FrozenInputs(unittest.TestCase):
    def test_rules_only_cover_exact_study_revisions(self):
        config = ROOT / ".vale.ini"
        if not config.is_file():
            return  # The study export omits editor settings.
        _, marker, rules = config.read_text().partition(PRESERVED)
        self.assertTrue(marker)
        # A change to a current file must retire its exception, even if the historical export can reconstruct the old bytes.
        directory = ROOT / current("bench/measurements")
        receipts = {}
        for name in ("compute", "migration", "mdp-screening", "preserved"):
            for line in (directory / f"{name}.sha256").read_text().splitlines():
                digest, path = line.split("  ", 1)
                receipts.setdefault(current(path), set()).add(digest)
        for line in (
            (ROOT / current(STUDIES) / "registered.sha256").read_text().splitlines()
        ):
            digest, path = line.split("  ", 1)
            receipts.setdefault(current(STUDIES / path), set()).add(digest)

        checked = set()
        for pattern in re.findall(r"^\[([^\]]+)\]$", rules, re.MULTILINE):
            for name in expand(pattern):
                path = Path(name)
                with self.subTest(path=path):
                    self.assertNotIn(path, checked)
                    self.assertIn(path, receipts)
                    self.assertEqual((ROOT / path).resolve(), ROOT / path)
                    digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                    self.assertIn(
                        digest, receipts[path], f"remove {path} from .vale.ini"
                    )
                checked.add(path)
        self.assertTrue(checked)
        self.assertNotIn("BasedOnStyles", rules)

    def test_preserve_measured_markdown(self):
        config = ROOT / ".rumdl.toml"
        if not config.is_file():
            return  # The standalone study package omits editor settings.
        rules = tomllib.loads(config.read_text())["per-file-ignores"]
        # These protocols and proofs have fixed input receipts in the study archives.
        entries = (
            (ROOT / current(STUDIES) / "registered.sha256").read_text().splitlines()
        )
        registered = {}
        for line in entries:
            checksum, name = line.split("  ")
            path = STUDIES / name
            self.assertNotIn(path, registered)
            self.assertEqual(fingerprint(path), checksum, name)
            self.assertIn(str(current(path)), rules)
            registered[path] = checksum
        # These two analytic protocols record their commitments in the local tests.
        for name, tests in (
            ("proposals", "test_proposals"),
            ("replicas", "test_replicas"),
        ):
            folder = ROOT / current(STUDIES) / "parallel" / name
            checksum = fingerprint(STUDIES / "parallel" / name / "protocol.md")
            self.assertIn(checksum, (folder / f"{tests}.py").read_text())
        for key, ignored in rules.items():
            file = Path(key.removeprefix("crates/"))
            if not file.is_relative_to(STUDIES):
                continue
            with self.subTest(file=file):
                if file in registered:
                    self.assertIn(ignored, (["MD001"], ["MD013"], ["MD001", "MD013"]))
                    continue
                self.assertEqual(len(ignored), 1)
                study = file.parent.name
                if study in {"proposals", "replicas"}:
                    self.assertEqual(file, STUDIES / "parallel" / study / "protocol.md")
                    self.assertEqual(ignored, ["MD013"])
                    continue
                index = ROOT / current("bench/measurements") / f"{study}.sha256"
                checksum = fingerprint(file)
                self.assertIn(f"{checksum}  {file}", index.read_text().splitlines())

    def test_measured_files(self):
        inventory = {}
        expected = set()
        for filename, check in DOCUMENTS.items():
            path = STUDIES / filename
            expected.add(current(path).as_posix())
            with self.subTest(protocol=path):
                self.assertEqual(fingerprint(path), check)
        for folder, names in FILES.items():
            study = Path(folder).name
            if study in {"recursive", "segments"}:
                study = "arena"
            if folder.startswith("parallel/") and study not in {
                "bitwise",
                "blocks",
                "horizons",
            }:
                path = ROOT / current(STUDIES) / "parallel" / study / "source.sha256"
            else:
                path = ROOT / current("bench/measurements") / f"{study}.sha256"
            if path not in inventory:
                inventory[path] = {}
                for line in path.read_text().splitlines():
                    checksum, filename = line.split("  ", 1)
                    inventory[path].setdefault(filename, []).append(checksum)
            for name in names.split():
                member = STUDIES / folder / name
                expected.add(current(member).as_posix())
                with self.subTest(member=member):
                    digest = fingerprint(member)
                    key = name if study in {"motion", "move"} else member.as_posix()
                    self.assertEqual(inventory[path].get(key), [digest])

        # The studies package omits editor settings but still carries every measured input.
        config = ROOT / ".vale.ini"
        if config.is_file():
            for study, pattern in COLLECTORS.items():
                index = ROOT / current("bench/measurements") / f"{study}.sha256"
                entries = index.read_text().splitlines()
                for filename in expand(pattern):
                    path = (
                        Path(filename)
                        if filename.startswith("crates/")
                        else STUDIES / filename
                    )
                    expected.add(current(path).as_posix())
                    with self.subTest(path=path):
                        checksum = fingerprint(path)
                        self.assertIn(f"{checksum}  {path.as_posix()}", entries)
            sections = re.findall(
                r"^\[((?:bench/compare/compute|crates)/[^]]+)\]$",
                config.read_text().partition(PRESERVED)[0],
                re.MULTILINE,
            )
            self.assertEqual({p for s in sections for p in expand(s)}, expected)


if __name__ == "__main__":
    unittest.main()
