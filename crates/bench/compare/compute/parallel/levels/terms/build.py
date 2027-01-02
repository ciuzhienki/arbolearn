"""Stage the two-sum correction without modifying the earlier levels implementation."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXPECTED = {
    "kernel.rs": "01ecdaffd23421f416dd7122f6df19ae5c4fc7815a87315dad646c532f41e5d1",
    "simulate.rs": "8653f66ab14249ed83dad469abaa1b480ccb0aea95f409984d171ecdd05def73",
}


def stage(parent):
    source = parent / "levels"
    source.mkdir()
    factor = parent / "factor"
    factor.mkdir()
    packed = BASE.parent / "factor" / "packed.rs"
    (factor / packed.name).write_bytes(packed.read_bytes())
    for path in [*BASE.glob("*.rs"), BASE / "build.py"]:
        raw = path.read_bytes()
        if path.name in EXPECTED:
            if (
                hashlib.sha256(raw).hexdigest() != EXPECTED[path.name]
                or raw.count(b"fn conditional<") != 1
            ):
                raise ValueError("unrecognized accumulator source")
            overlay = "device.rs" if path.name == "kernel.rs" else "host.rs"
            raw = (
                raw.replace(b"fn conditional<", b"fn fallback<")
                + b"\n"
                + (HERE / overlay).read_bytes()
            )
        elif path.name == "tests.rs":
            raw += b"\n" + (HERE / "tests.rs").read_bytes()
        (source / path.name).write_bytes(raw)
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--deps", type=Path)
    args = p.parse_args()
    args.work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work.parent) as temp:
        src = stage(Path(temp))
        flags = ["--deps", args.deps] if args.deps else []
        subprocess.run(
            [sys.executable, "-BS", src / "build.py", "--work", args.work, *flags],
            check=True,
        )
    inputs = {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        for name in ("device.rs", "host.rs", "tests.rs", "build.py")
    }
    (args.work / "terms.json").write_text(json.dumps(inputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
