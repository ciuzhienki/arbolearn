"""Compile against the isolated posterior, optionally reusing the learning worker's library."""
# usage: python3 -BS build.py DEST [--arm LINKER] [--existing PATH]

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from stage import FLAGS, ROOT, stage

LEARN = HERE.parent / "coupled" / "learn"
SOURCES = [
    HERE / name
    for name in (
        "build.py",
        "experiment.rs",
        "sample.rs",
        "engine.rs",
        "engine/grid.rs",
        "engine/term.rs",
    )
]
SOURCES.extend(
    [LEARN / "round.rs", LEARN / "round/integer.rs", HERE.parent / "stage.py"]
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_main(dest, arm, existing):
    flags = ["rustc", *FLAGS]
    if arm:
        flags.extend(
            [
                "--target",
                "aarch64-unknown-linux-gnu",
                f"-Clinker={arm.resolve()}",
                "-Clinker-flavor=gcc",
            ]
        )
    if existing:
        dest.mkdir(parents=True)
        sources = []
        for line in (existing / "inputs.sha256").read_text().splitlines():
            expected, filename = line.split("  ")
            path = ROOT / filename
            if digest(path) != expected:
                raise ValueError(filename)
            if path != LEARN / "fit.rs":
                sources.append(path)
        lib = existing / "libarbolearn.rlib"
    else:
        sources = stage(dest, ("coupled", "gradient", "owners"))
        lib = dest / "libarbolearn.rlib"
        subprocess.run(
            [
                *flags,
                "--cfg",
                'feature="search"',
                "--crate-type",
                "rlib",
                "--crate-name",
                "arbolearn",
                dest / "src/lib.rs",
                "-o",
                lib,
            ],
            check=True,
        )
    for name in ("coupled.rs", "gradient.rs", "owners.rs", "linear.rs"):
        if HERE.parent / name not in sources:
            raise ValueError(name)
    receipt = dest / "inputs.sha256"
    receipt.write_text(
        "".join(
            f"{digest(p)}  {p.relative_to(ROOT)}\n"
            for p in sorted(set(sources + SOURCES))
        )
    )
    worker = dest / "experiment"
    subprocess.run(
        [*flags, HERE / "experiment.rs", "--extern", f"arbolearn={lib}", "-o", worker],
        check=True,
    )
    print("sources", digest(receipt), "binary", digest(worker))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--existing", type=Path)
    cli.add_argument("--arm", type=Path)
    opt = cli.parse_args()
    compile_main(opt.dest, opt.arm, opt.existing)
