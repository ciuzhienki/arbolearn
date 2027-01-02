"""Public scheduling contract for the price update screen."""

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
METHODS = (
    "separate",
    "joint",
    "skip3",
    "skip",
    "tree",
    "max",
    "skipmax",
    "maxtree",
    "update",
    "maxupdate",
)
MAX = ("max", "skipmax", "maxtree", "maxupdate")
INDEXED = ("tree", "maxtree")
DELTA = ("update", "maxupdate")
FEEDS = ("refresh", "hidden", "spread", "cluster", "repeat", "hold", "raise")
SPARSE = ("spread", "cluster", "raise")
SHAPES = ((1, 65), (64, 257), (1024, 257), (4096, 65), (4096, 257))
PRIMARY = SHAPES[2:4]
DEV_CASE = "4d7eac81db625029"
LIMIT = 600
TIMEOUT = 30
RSS = 512 * 1024
FLAGS = (
    "--edition=2024",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Clto=off",
    "-Coverflow-checks=no",
    "-Cstrip=symbols",
    "-Dwarnings",
)
PORTABLE = {"plan.py", "capture.py", "ledger.py", "review.py"}


def flags(machine):
    if machine == "aarch64":
        return [
            *FLAGS,
            "--target=aarch64-unknown-linux-gnu",
            "-Ctarget-cpu=neoverse-n1",
        ]
    require(machine == "x86_64", "unknown host")
    return [*FLAGS, "-Ctarget-cpu=native"]


REGISTRATION = HERE / "source.sha256"
LOCK = HERE / "lock.json"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save(path, data):
    with path.open("x") as f:
        print(dump(data), file=f)


def load(file):
    return json.loads(file.read_text())


class Job(NamedTuple):
    key: str
    n: int
    w: int
    feed: str
    method: str

    def command(self, worker):
        return [worker, self.method, self.feed, self.key, str(self.n), str(self.w)]

    @property
    def payload(self):
        if self.feed in SPARSE:
            return self.n * 4
        return 0 if self.feed == "hold" else self.n * self.w

    @property
    def reports(self):
        return self.n if self.method in MAX else 3 * self.n

    @property
    def size(self):
        return 16 + 4 * self.n * self.w + 11 * 20 * self.reports + 10 * self.payload


def jobs(dev):
    tasks = []
    for i in range(1 if dev else 4):
        key = DEV_CASE if dev else sha(f"arbolearn/pricing/cpu/v1/{i}".encode())[:16]
        for g in (1,) if dev else (2, 3, 0, 1, 4):
            n, w = SHAPES[g]
            for f, feed in enumerate(FEEDS):
                first = (g + f + 2 * (i // 2)) % len(METHODS)
                methods = METHODS[first:] + METHODS[:first]
                if i % 2:
                    methods = methods[::-1]
                for method in ("oracle", *methods):
                    tasks.append(Job(key, n, w, feed, method))
    return tasks


def verify_sources(portable=False):
    seen = set()
    entries = REGISTRATION.read_text().splitlines()
    for entry in entries:
        digest, name = entry.split("  ", 1)
        require(Path(name).name == name and name not in seen, "source path")
        seen.add(name)
        if not portable or name in PORTABLE:
            require(fingerprint(HERE / name) == digest, "source drift")
    require(PORTABLE <= seen, "runner registration")
    return fingerprint(REGISTRATION)


def build(work, machine):
    work.mkdir(exist_ok=False)
    exe = work / "worker"
    sources = verify_sources()
    linker = []
    env = os.environ.copy()
    zig = None
    if machine != platform.machine():
        require(machine == "aarch64", "unsupported cross compilation")
        zig = subprocess.check_output(["zig", "version"], text=True).strip()
        wrapper = work / "cross-cc"
        wrapper.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        wrapper.chmod(0o700)
        linker = [f"-Clinker={wrapper}"]
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "local"),
        )
    sysroot = subprocess.check_output(
        ["rustc", "--print", "sysroot"], text=True
    ).strip()
    subprocess.run(
        [
            "rustc",
            *flags(machine),
            *linker,
            f"--remap-path-prefix={HERE}=pricing",
            f"--remap-path-prefix={sysroot}=rust",
            HERE / "worker.rs",
            "-o",
            exe,
        ],
        check=True,
        env=env,
    )
    require(sources == verify_sources(), "source changed during build")
    image = exe.read_bytes()
    require(
        not any(os.fsencode(x) in image for x in (Path.home(), HERE, work, sysroot)),
        "embedded build path",
    )
    save(
        work / "build.json",
        {
            "flags": flags(machine),
            "zig": zig,
            "compiler": subprocess.check_output(
                ["rustc", "-Vv"], text=True
            ).splitlines(),
            "sources": sources,
            "binary": fingerprint(exe),
            "machine": machine,
        },
    )


def identity(work, dev, portable=False):
    info = load(work / "build.json")
    require(
        info["binary"] == fingerprint(work / "worker")
        and info["sources"] == verify_sources(portable)
        and info["flags"] == flags(info["machine"]),
        "build drift",
    )
    return {
        "development": dev,
        "build": info,
        "sequence": sha(dump(jobs(dev)).encode()),
    }
