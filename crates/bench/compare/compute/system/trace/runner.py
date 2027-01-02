# usage: python3 -BS runner.py
"""Hash the live tensors from a single CPU replay and retain the causal checks."""

import hashlib
import json
import lzma
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST = "dqn::plan::cpu::decision::compute::window::trace::diagnose"
HEADER = struct.Struct("<5I")
PARAMS = 2418
STEPS = 384


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def take(stream, n):
    data = stream.read(n)
    require(len(data) == n, "partial trace")
    return data


def compact(stream, steps=STEPS):
    """Keep both models at 31, selected tensors at 32, and the final optimizer state."""
    rows = []
    tensors = {}
    for t in range(1, steps + 1):
        step, clock, n, width, loss = HEADER.unpack(take(stream, HEADER.size))
        require(
            (step, clock) == (t, t) and n in (4, 6, 8, 16) and width <= 13,
            "bad step or width",
        )
        sizes = [127 * n, n, n, n, *([PARAMS] * 5)]
        batch = [take(stream, 4 * size) for size in sizes]
        rows.append([step, clock, n, width, loss, *map(sha, batch)])
        if t == 31:
            tensors["online"] = batch[7].hex()
            tensors["target"] = batch[8].hex()
        if t == 32:
            tensors["hidden"] = batch[0].hex()
            tensors["decisions"] = [v.hex() for v in batch[1:4]]
        if t == steps:
            tensors["final"] = [v.hex() for v in batch[5:]]
    footer = json.loads(stream.readline(8192))
    return {"steps": rows, "tensors": tensors, "footer": footer}


def retain(partial, item):
    partial.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
    partial.flush()
    os.fsync(partial.fileno())


def read(stream, partial):
    prefix = []
    for _ in range(8):
        line = stream.readline(1024)
        if line == b"TRACE1\n":
            break
        prefix.append(line)
    require(line == b"TRACE1\n" and b"running 1 test" in b"".join(prefix), "test start")
    header = json.loads(stream.readline(8192))
    retain(partial, header)
    traces = []
    for _ in range(10):
        traces.append(compact(stream))
        retain(partial, traces[-1])
    require(stream.readline(64) == b"END1\n", "extra trace bytes")
    tail = stream.read(4096)
    require(
        b"1 passed; 0 failed; 0 ignored" in tail and not stream.read(1),
        "incomplete test",
    )
    return {"header": header, "traces": traces}


def run(program):
    env = {"PATH": os.defpath, "LANG": "C"}
    for name in (
        "RAYON_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        env[name] = "1"
    command = [program, "--ignored", "--exact", TEST, "--nocapture", "--test-threads=1"]
    with (
        (HERE / "progress.jsonl").open("x") as partial,
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            command, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=errors
        ) as child,
    ):
        try:
            output = read(child.stdout, partial)
            require(
                child.wait(timeout=10) == 0 and not errors.tell(), "test process failed"
            )
        except BaseException:
            child.kill()
            child.wait()
            errors.seek(0)
            sys.stderr.buffer.write(errors.read(4096))
            raise
    return output


def processor(description):
    cpu = {}
    for line in description.splitlines():
        key, _, value = line.partition(":")
        if key.strip() in ("CPU implementer", "CPU part"):
            require(
                cpu.setdefault(key.strip(), value.strip()) == value.strip(), "mixed CPU"
            )
    return cpu


def main():
    program = HERE / "system-runner"
    cfg = json.loads((HERE / "trace.json").read_bytes())
    cpu = processor(Path("/proc/cpuinfo").read_text())
    require(
        cfg["arch"] == platform.machine() == "aarch64"
        and cpu == {"CPU implementer": "0x41", "CPU part": "0xd0c"}
        and cfg["binary"] == sha(program.read_bytes())
        and cfg["study"] == sha((HERE / "study.sha256").read_bytes()),
        "wrong processor or deployment",
    )
    records = HERE / "records"
    records.mkdir()
    metadata = {
        "cpu": cpu,
        "python": platform.python_version(),
        "libc": os.confstr("CS_GNU_LIBC_VERSION"),
        "build": cfg,
        "runner": sha(Path(__file__).read_bytes()),
    }
    (HERE / "started.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
    output = run(program)
    output["metadata"] = metadata
    raw = json.dumps(output, separators=(",", ":"), sort_keys=True).encode()
    path = records / "aarch64.json.xz"
    with path.open("xb") as dst:
        dst.write(lzma.compress(raw, preset=3))
        dst.flush()
        os.fsync(dst.fileno())
    require(lzma.decompress(path.read_bytes()) == raw, "archive mismatch")
    print(len(raw), path.stat().st_size, sha(path.read_bytes()))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("usage: python3 -BS runner.py")
    main()
