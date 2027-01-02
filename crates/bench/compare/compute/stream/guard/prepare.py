# usage: python3 -BS prepare.py DIRECTORY
"""Build the Huber fallback collector in a new private copy of the CPU example."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))

import build
import integer
from records import HERE, digest, require, verify


def staged():
    return {
        "average.rs": integer.variant(),
        "guard.rs": (DIR / "guard.rs").read_bytes(),
        "mod.rs": (HERE / "mod.rs").read_bytes() + b"\nmod guard;\n",
    }


def fingerprint():
    for path in ("collector.sha256", "analysis.sha256", "sensitivity.sha256"):
        verify(HERE / path, HERE)
    base = build.fingerprint()
    require(
        hashlib.sha256(base).hexdigest()
        == (HERE / "worker.sha256").read_text().split()[0],
        "primary CPU sources changed",
    )
    parts = [
        f"{hashlib.sha256(data).hexdigest()}  staged/bench/stream/{key}\n"
        for key, data in staged().items()
    ]
    parts.append(
        f"{digest(DIR / 'prepare.py')}  {Path(__file__).resolve().relative_to(build.ROOT)}\n"
    )
    return base + "".join(parts).encode()


def prepare(directory):
    inputs = fingerprint()
    build.stage(directory)
    module = directory / "bench/stream"
    for name, contents in staged().items():
        (module / name).write_bytes(contents)
    artifacts = subprocess.check_output(
        [
            "cargo",
            "test",
            "--manifest-path",
            directory / "Cargo.toml",
            "--release",
            "--offline",
            "--locked",
            "--features",
            "cpu-fast,mlp-plan",
            "--example",
            "q_stream",
            "--no-run",
            "--message-format=json-render-diagnostics",
        ]
    )
    [binary] = [
        Path(row["executable"])
        for row in map(json.loads, artifacts.splitlines())
        if row.get("executable") and row["target"]["name"] == "q_stream"
    ]
    require(
        inputs == fingerprint()
        and all(
            (module / name).read_bytes() == content
            for name, content in staged().items()
        ),
        "inputs changed during compilation",
    )
    (directory / "inputs.sha256").write_bytes(inputs)
    shutil.copy2(binary, directory / "worker")
    print(f"{digest(directory / 'inputs.sha256')}  inputs.sha256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS prepare.py DIRECTORY",
    )
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory.resolve())
