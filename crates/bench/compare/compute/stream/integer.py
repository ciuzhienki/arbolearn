# usage: python3 -BS integer.py DIRECTORY
"""Prepare a control worker differing only in the comparison of reversal counts."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import build
from records import HERE, digest, require, verify

OLD = "if self.seen > 1 && fraction > self.changes / (self.seen - 1) as f64 {"
NEW = """let previous = self.changes * self.order.len() as f64;
            assert!((previous - previous.round()).abs() < 1e-9);
            if self.seen > 1 && changed * (self.seen - 1) > previous.round() as usize {"""


def variant():
    text = build.AVERAGE.read_text()
    require(text.count(OLD) == 1, "unrecognized stability rule")
    return text.replace(OLD, NEW).encode()


def prepare(directory):
    verify(HERE / "collector.sha256", HERE)
    original = build.fingerprint()
    require(
        f"{hashlib.sha256(original).hexdigest()}  inputs.sha256\n"
        == (HERE / "worker.sha256").read_text(),
        "worker inputs changed",
    )
    build.stage(directory)
    path = directory / "bench/stream/average.rs"
    path.write_bytes(variant())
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
        original == build.fingerprint() and variant() == path.read_bytes(),
        "change during build",
    )
    shutil.copy2(binary, directory / "worker")
    print(f"{digest(path)}  average.rs")
    print(f"{digest(directory / 'worker')}  worker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, usage="python3 -BS integer.py DIRECTORY"
    )
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory.resolve())
