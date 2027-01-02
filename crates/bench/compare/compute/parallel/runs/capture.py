"""Record two matched CPU builds on a single Linux CPU. Never replace a run."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

ARCH = ("aarch64", "x86_64")
CHECK = "checked tables, chance transitions, and caller row errors\n"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def schedule(reveal):
    keys = reveal.splitlines()
    require(len(keys) == 8 and len(set(keys)) == 8, "eight different keys")
    lanes = set()
    for i, (panel, key) in enumerate(zip("abcdefgh", keys, strict=True)):
        raw = bytes.fromhex(key)
        require(len(raw) == 32 and raw.hex() == key, "panel key")

        def word(tag, salt=raw):
            return int(sha(salt + b"/batch-repeat/" + tag)[:16], 16)

        first = word(b"seeds") if i else 37
        current = set(range(first, first + 8))
        require(first <= 2**64 - 8 and lanes.isdisjoint(current), "seed interval")
        lanes.update(current)
        for order in ("ba", "ab") if i % 2 else ("ab", "ba"):
            yield panel, order, first, word(b"timing")


def tasks(reveal):
    for order in ("ab", "ba"):
        yield order, ["--check"]
    for _, order, seed, timing in schedule(reveal):
        yield order, ["--panel", str(seed), str(timing)]


def build_ids(directory):
    return {order: sha((directory / order).read_bytes()) for order in ("ab", "ba")}


def execute(binary, args):
    import resource

    def cpu():
        cost = resource.getrusage(resource.RUSAGE_CHILDREN)
        return round(1e6 * (cost.ru_utime + cost.ru_stime)), cost.ru_maxrss

    before = cpu()[0]
    start = time.time_ns()
    mark = time.monotonic_ns()
    child = subprocess.run(
        [binary, *args], capture_output=True, timeout=180, check=True
    )
    elapsed = time.monotonic_ns() - mark
    after, peak = cpu()
    require(not child.stderr, "worker diagnostic")
    out = child.stdout.decode("ascii")
    if args == ["--check"]:
        require(out == CHECK, "preflight failed")
    return [binary.name, args, start, elapsed, after - before, peak, out]


def capture(directory, reveal, output):
    arch = platform.machine()
    require(platform.system() == "Linux" and arch in ARCH, "Linux host")
    allowed = os.sched_getaffinity(0)
    require(len(allowed) == 1, "pin one CPU")
    executables = directory.resolve()
    jobs = list(tasks(reveal))
    header = {
        "architecture": arch,
        "binaries": build_ids(executables),
        "kernel": platform.release(),
        "loader": os.confstr("CS_GNU_LIBC_VERSION"),
        "cpu": min(allowed),
        "resolution_ns": round(1e9 * time.get_clock_info("monotonic").resolution),
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "python": platform.python_version(),
    }
    with output.open("xb", buffering=0) as target:
        target.write(encode(header))
        for order, args in jobs:
            target.write(encode(execute(executables / order, args)))
    require(build_ids(executables) == header["binaries"], "binary changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bin", type=Path, required=True)
    cli.add_argument("--keys", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    capture(opt.bin, opt.keys.read_text(encoding="ascii"), opt.out)
