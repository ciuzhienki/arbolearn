"""Link the CPU certificate service and transport experiment from one locked build."""

import argparse
import runpy
import subprocess
import sys
from pathlib import Path

import instrument

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RESIDENT = HERE.parent / "resident"
sys.path.insert(0, str(RESIDENT))
import order
import study as s


def identity():
    local = s.listing(
        ROOT,
        [
            *HERE.glob("*.rs"),
            *instrument.inputs(),
            HERE / "build.py",
            HERE / "instrument.py",
            RESIDENT / "build.py",
        ],
    )
    return {
        "library": s.library(),
        "parent": s.build_sources(),
        "source": order.digest(local),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
    }


def verify(work):
    receipt = s.read(work / "receipt.json")
    s.require(
        receipt == {**identity(), **{f: s.sha(work / f) for f in ("worker", "exact")}},
        "worker or build inputs changed",
    )
    return receipt


def build(work, check):
    work = work.resolve()
    work.mkdir(parents=True)
    before = identity()
    src = instrument.write(work)
    paths = runpy.run_path(str(RESIDENT.parent / "endplay/build.py"))["network"](
        work, True
    )
    parent = runpy.run_path(str(RESIDENT / "build.py"))
    parent["LIBS"].extend(["cubecl_runtime", "cubecl_environment"])
    libs = parent["libraries"]((work / "build.jsonl").read_bytes())
    common = [
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={work}=worker",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
        *paths[: paths.index("--extern")],
    ]
    for name, extra in (
        ("exact", ["-Ccodegen-units=1", *libs[:2], HERE / "exact.rs"]),
        (
            "worker",
            [
                "-Ccodegen-units=16",
                "--crate-name=transport_compare",
                "--cfg",
                'feature="cuda"',
                *libs,
                src,
            ],
        ),
    ):
        flags = common + extra
        if check:
            subprocess.run(
                [
                    "clippy-driver",
                    *flags,
                    "--test",
                    "--emit=metadata",
                    "--out-dir",
                    work,
                ],
                cwd=ROOT,
                check=True,
            )
            unit = work / f"test-{name}"
            subprocess.run(
                ["rustc", *flags, "--test", "-o", unit], cwd=ROOT, check=True
            )
            subprocess.run([unit, "--test-threads=1"], cwd=ROOT, check=True)
        subprocess.run(["rustc", *flags, "-o", work / name], cwd=ROOT, check=True)
    after = identity()
    s.require(before == after, "build inputs changed")
    s.save(
        work / "receipt.json",
        {**after, **{f: s.sha(work / f) for f in ("worker", "exact")}},
    )
    verify(work)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    opt = cli.parse_args()
    build(opt.work, opt.check)
