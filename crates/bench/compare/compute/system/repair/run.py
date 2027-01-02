# usage: python3 -BS run.py DIRECTORY
"""Run the fixed batches in fresh CPU processes using local Cargo dependencies."""

import argparse
import hashlib
import json
import os
import platform
import runpy
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
USAGE = "python3 -BS run.py DIRECTORY"
BASE = HERE.parent / "margins"
PREVIOUS = runpy.run_path(str(BASE / "run.py"))
ARCHES = PREVIOUS["ARCHES"]
PANELS = PREVIOUS["PANELS"]


def groups():
    rows = [line.split() for line in (HERE / "seeds.txt").read_text().splitlines()]
    prior = {int(s) for group in PREVIOUS["groups"]().values() for s in group}
    current = {int(s) for _, s in rows}
    if (
        [p for p, _ in rows] != list("DV" + "A" * 16 + "B" * 16)
        or len(current) != 34
        or not all(0 <= s < 2**64 for s in current)
        or current & prior
    ):
        raise ValueError("invalid or overlapping seed panels")
    return {key: [s for p, s in rows if key == p] for key in PANELS}


def assemble(path):
    """Reuse the registered data generation and the task loop verbatim."""
    src = (BASE / "probe.rs").read_text()
    parts = [
        ("type Result<T>", "type Policy"),
        ("const STEPS:", "#[allow(dead_code)]"),
        ("#[derive(PartialEq, Serialize)]", "fn words("),
        ("struct Run {", "    fn train("),
        ("    fn task(", ""),
    ]
    with path.open("x") as stream:
        for first, end in parts:
            if src.count(first) != 1 or (end and src.count(end) != 1):
                raise ValueError("unexpected replay source")
            start = src.index(first)
            stop = src.index(end, start) if end else len(src)
            stream.write(src[start:stop])


def build(directory):
    setup = directory / "setup.rs"
    assemble(setup)
    cmd = [
        "cargo",
        "build",
        "--locked",
        "--offline",
        "--release",
        "--example",
        "average",
        "--manifest-path",
        "crates/burn/Cargo.toml",
        "--message-format=json-render-diagnostics",
    ]
    required = {
        "arbolearn",
        "arbolearn_envs",
        "arbolearn_burn",
        "serde",
        "serde_json",
        "burn_pack",
    }
    libraries = {}
    paths = set()
    for entry in map(json.loads, subprocess.check_output(cmd, cwd=ROOT).splitlines()):
        if entry["reason"] != "compiler-artifact":
            continue
        for name in map(Path, entry["filenames"]):
            if name.suffix in (".rlib", ".so", ".dylib"):
                paths.add(name.parent)
            key = entry["target"]["name"]
            if name.suffix == ".rlib" and key in required:
                libraries[key] = name
    if set(libraries) != required:
        raise ValueError("missing libraries")
    args = ["rustc", "--edition=2024", "-O"]
    for path in sorted(paths):
        args.extend(["-L", f"dependency={path}"])
    for key, path in libraries.items():
        args.extend(["--extern", f"{key}={path}"])
    binary = directory / "probe"
    subprocess.run(
        [*args, HERE / "probe.rs", "-o", binary],
        check=True,
        env=dict(os.environ, REPAIR_REPLAY=str(setup)),
    )
    return binary


def compact(data):
    """Replace each canonical tensor stream with its host SHA-256 digest."""
    import time

    start = time.monotonic_ns()
    result = []
    for line in data.splitlines():
        if line.startswith(b"H "):
            code, label, *fields = line.split()
            if len(fields) != 4 or len({len(f) for f in fields}) != 1 or not fields[0]:
                raise ValueError("incomplete state")
            digests = [
                hashlib.sha256(bytes.fromhex(f.decode("ascii"))).hexdigest().encode()
                for f in fields
            ]
            line = b" ".join([code, label, *digests])
        result.append(line)
    elapsed = time.monotonic_ns() - start
    result.append(f"K {elapsed}".encode())
    return b"\n".join(result) + b"\n"


def collect(binary, panel, seeds, environment):
    """Separate the record stream from failures and account for both."""
    import resource
    import time

    def cpu():
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        return round((r.ru_utime + r.ru_stime) * 1e9)

    digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    arch = platform.machine()
    start = cpu()
    now = time.monotonic_ns()
    try:
        worker = subprocess.run(
            [binary, *seeds],
            check=False,
            env=environment,
            capture_output=True,
            timeout=180,
        )
        status, output, messages = worker.returncode, worker.stdout, worker.stderr
    except subprocess.TimeoutExpired as error:
        status, output, messages = 124, error.stdout or b"", error.stderr or b""
    elapsed = time.monotonic_ns() - now
    used = cpu() - start
    first = f"P {arch} {panel} {elapsed} {used} {digest}\n".encode()
    if status or messages:
        details = f"failure {status} stdout {len(output)} stderr {len(messages)}"
        trace = hashlib.sha256(messages).hexdigest()
        return status or 1, first + f"{details} {trace}\n".encode()
    return status, compact(first + output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    folder = cli.parse_args().directory.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "records").mkdir()
    arch = platform.machine()
    if arch not in ARCHES:
        raise ValueError("use a registered Linux processor")
    os.environ.setdefault("CARGO_TARGET_DIR", str(folder / "build"))
    os.environ.setdefault("CARGO_BUILD_JOBS", "2")
    os.environ.update(
        CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0", RAYON_NUM_THREADS="1"
    )
    program = build(folder)
    for phase, panel in groups().items():
        status, data = collect(program, phase, panel, os.environ)
        with (folder / "records" / f"{arch}-{phase}.txt").open("xb") as stream:
            stream.write(data)
        if status or data.count(b"\nS ") != 4 * len(panel):
            raise RuntimeError(f"failed panel {phase}")
        print(f"wrote {arch} panel {phase}")
