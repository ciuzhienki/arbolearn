"""Prospective follow-up on short calls and on separate search and read schedules."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))

from record import describe, invoke, monitor
from slate import CASES, ROUNDS, TOP, Job, digest, number, require, verify
from stage import DEVICE, signature

EXTRA = {
    "Solo": (1, 4, 16, "f32", "one"),
    "Boundary": (61, 4, 16, "f32", "one"),
    "Double": (193, 4, 16, "f64", "one"),
    "Visit": (193, 4, 1, "f32", "one"),
    "Slots": (513, 32, 16, "f32", "one"),
    "Large": (4097, 4, 16, "f32", "one"),
}
ALL = {**CASES, **EXTRA}
SHORT = ("Short", *EXTRA.keys())
ARMS = (64, 63, 0, 1, 4, 32)
STAGED = "62552f3fafe1c86a01f044cef04860e82366d15d98a8707b0b84c05193b76f70"


class Packet(NamedTuple):
    job: Job
    reps: int

    def line(self):
        return self.job.line().rstrip() + f" {self.reps}\n"


def requests(key):
    for block in range(ROUNDS):
        cells = [(task, name) for name in ALL for task in ("play", "fresh")]
        for task, name in sorted(
            cells, key=lambda pair: number(key, "order", block, *pair)
        ):
            arms = tuple(
                sorted(ARMS, key=lambda arm: number(key, "arm", block, task, name, arm))
            )
            seed = number(key, "model", block, name)
            repeats = (32 if task == "play" else 8) if name in SHORT else 1
            yield Packet(
                Job(f"{block:02d}-{name}", task, seed, ALL[name], arms + arms[::-1]),
                repeats,
            )


def keys(path):
    verify()
    for line in (DIR / "sources.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        source = TOP / name
        require(
            not source.is_symlink() and digest(source.read_bytes()) == expected,
            f"changed resolution input {name}",
        )
    seeds = path.read_text().splitlines()
    hashes = (DIR / "commitments.sha256").read_text().splitlines()
    for name, key, entry in zip("cd", seeds, hashes, strict=True):
        require(
            len(key) == 64 and entry == f"{digest(key.encode())}  {name}", f"key {name}"
        )
    return dict(zip("cd", seeds, strict=True))


def build(work, stage_only):
    source = work / "source"
    require(
        source.is_dir() and not source.is_symlink(),
        "run stage.py in a new directory first",
    )
    dest = source / DEVICE / "bin/paired.rs"
    with dest.open("xb") as out:
        out.write((DIR / "paired.rs").read_bytes())
    files = [p.relative_to(source) for p in source.rglob("*") if p.is_file()]
    require(signature(source, files) == STAGED, "changed staged code")
    print(len(files), STAGED, flush=True)
    if stage_only:
        return
    target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--features",
            "cuda",
            "--manifest-path",
            str(source / "crates/device/Cargo.toml"),
            "--bin",
            "paired",
            "--target-dir",
            str(target),
        ],
        check=True,
    )
    program = work / "paired"
    with (target / "release/paired").open("rb") as src, program.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    program.chmod(0o755)
    print(digest(program.read_bytes()), program.name)


def collect(work, path, seeds):
    program = work / "paired"
    for name, key in seeds.items():
        folder = path / name
        folder.mkdir(parents=True)
        jobs = list(requests(key))
        meta = describe(program, name)
        meta["jobs"] = digest("".join(j.line() for j in jobs).encode())
        with monitor(folder / "gpu.csv", meta["cpus"]):
            meta["elapsed_ns"] = invoke(program, folder, name, [jobs])
        (folder / "machine.json").write_text(
            json.dumps(meta, sort_keys=True, indent=2) + "\n"
        )
        print(name, len(jobs), meta["elapsed_ns"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--build", action="store_true")
    options.add_argument("--stage-only", action="store_true")
    options.add_argument("--collect", type=Path)
    parser.add_argument("--keys", type=Path, default=DIR / "reveal.txt")
    args = parser.parse_args()
    if args.collect:
        collect(args.work.resolve(), args.collect, keys(args.keys))
    else:
        build(args.work.resolve(), args.stage_only)
