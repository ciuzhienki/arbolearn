# usage: python3 -BS diagnose.py
"""Run an isolated arithmetic diagnosis once on the matching processor."""

import hashlib
import json
import lzma
import os
import platform
import subprocess
import sys
from pathlib import Path

PREFIX = "dqn::plan::cpu::decision::compute::window::single::"
HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    with path.open("xb") as dst:
        dst.write(data)
        dst.flush()
        os.fsync(dst.fileno())
    if path.read_bytes() != data:
        raise ValueError("incomplete evidence")


def run():
    cfg = json.loads((HERE / "single.json").read_bytes())
    study = (HERE / "study.sha256").read_bytes()
    program = HERE / "system-runner"
    arch = platform.machine()
    identity = f"{sha(Path(__file__).read_bytes())}  crates/bench/compare/compute/system/single/runner.py"
    if (
        cfg["binary"] != sha(program.read_bytes())
        or arch != cfg["arch"]
        or cfg["study"] != sha(study)
        or identity not in study.decode().splitlines()
        or arch not in ("aarch64", "x86_64")
    ):
        raise ValueError("invalid deployment")
    folder = HERE / "records"
    folder.mkdir()
    write(HERE / "started.json", (HERE / "single.json").read_bytes())
    env = {
        "PATH": os.defpath,
        "LANG": "C",
        "RAYON_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    for name, flags in (
        ("one_step_and_projection_have_the_expected_dimensions", []),
        ("observe", ["--ignored"]),
    ):
        command = [program, *flags, "--exact", PREFIX + name, "--test-threads=1"]
        out = subprocess.check_output(command, cwd=HERE, env=env)
        if b"1 passed; 0 failed; 0 ignored" not in out:
            raise ValueError("missing test")
        print(name, "completed", flush=True)
    payload = (HERE / "diagnosis.jsonl").read_bytes()
    if len(payload.splitlines()) != 16:
        raise ValueError("incomplete cases")
    meta = {
        "build": cfg,
        "python": platform.python_version(),
        "libc": os.confstr("CS_GNU_LIBC_VERSION"),
        "records": sha(payload),
        "tests": 2,
        "threads": 1,
    }
    packed = lzma.compress(payload)
    write(folder / f"{arch}.jsonl.xz", packed)
    write(folder / f"{arch}.json", (json.dumps(meta, sort_keys=True) + "\n").encode())
    if lzma.decompress(packed) != payload:
        raise ValueError("archive mismatch")
    print(arch, len(payload), len(packed), sha(payload), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("usage: python3 -BS diagnose.py")
    run()
