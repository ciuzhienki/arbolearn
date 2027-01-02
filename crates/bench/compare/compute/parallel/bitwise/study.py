"""Paired device measurements and independent boundary diagnostics."""

import argparse
import json
import math
import shutil
import struct
import tempfile
from contextlib import ExitStack
from hashlib import sha256, shake_256
from pathlib import Path
from time import perf_counter_ns as clock

from solver import (
    DIRECT,
    FULL,
    HERE,
    NEWTON,
    SPARSE,
    H,
    audit,
    device,
    require,
    verify,
)

# isort: split
# Import the original measurement code from the directory selected by solver.
import collect
from plan import PAGES, labels, prefix
from samples import measure, telemetry

SPECS = (FULL, NEWTON, DIRECT, SPARSE)
MISSES = (
    (1213, 1, 64),
    (467, 1, 64),
    (807, 1, 64),
    (423, 0, 4),
    (423, 0, 64),
    (1242, 0, 64),
)
DOMAIN = b"arbolearn-bitwise-1"


def requests(key):
    require(len(key) == 32, "expected a raw 32-byte research key")
    words = struct.unpack("<192Q", shake_256(DOMAIN + key).digest(192 * 8))
    earlier = labels()
    require(len(set(words)) == 192 and set(words).isdisjoint(earlier), "duplicate")
    cases = {}
    for p in PAGES:
        index, family, inverse = MISSES[p]
        cases["stress", p, 1] = [(family, earlier[index - 256], inverse)]
        row = []
        for i in range(32):
            f, k = divmod((i + p) % 6, 2)
            row.append((f, words[32 * p + i], (4, 64)[k]))
        cases["new", p, 1] = row[:1]
        cases["new", p, 32] = row
    return cases


def order():
    for p in PAGES:
        yield "stress", p, 1
        for b in (1, 32) if p in (1, 2, 5) else (32, 1):
            yield "new", p, b


def request(items):
    return "".join(f"{f} {x} {i}\n" for f, x, i in items).encode("ascii")


def schedules():
    for cycle in range(4):
        for slot, offset in enumerate((0, 1, 3, 2)):
            yield cycle, slot, SPECS[(cycle + offset) % 4]


FILES = (
    "protocol.md",
    "proof.md",
    "solver.py",
    "study.py",
    "smoke.py",
    "repair.cu",
    "test_repair.cpp",
    "test_study.py",
    "../blocks/sources.sha256",
    "../blocks/tables/exceptions.tsv",
)


def lock():
    path = HERE / "sources.sha256"
    expected = "".join(f"{collect.digest(HERE / name)}  {name}\n" for name in FILES)
    require(path.read_text() == expected, "collection lock")
    return collect.digest(path)


def committed(commitment):
    text = f"{commitment}  key.bin\n{lock()}  sources.sha256\n"
    require((HERE / "commitment.sha256").read_text() == text, "commitment")


class Log:
    def __init__(self, stack, out):
        self.failure = out / "failed"
        self.file = stack.enter_context((out / "timing.jsonl").open("x", buffering=1))

    def emit(self, kind, **data):
        print(
            json.dumps({"kind": kind, **data}, separators=(",", ":"), allow_nan=False),
            file=self.file,
        )

    def audit(self, *_):
        raise ValueError("vector mismatch")


class Screen(collect.Request):
    def check(self, name, data):
        require(all(math.isfinite(x) for x in data), "nonfinite " + name)
        code = prefix(data, self.b, self.b)
        require(self.seen.setdefault(name, code) == code, "inconsistent output")
        if name not in ("rows", "tail", "initial", "newton"):
            require(code == self.seen["full"], "serial mismatch: " + name)
        first = prefix(data, self.b, 1)
        require(self.book.setdefault(name, first) == first, "prefix mismatch")

    def run(self, log, gpu, items, folder):
        print(self.key, flush=True)
        stream = request(items)
        with tempfile.TemporaryDirectory(dir=folder) as subdir:
            tmp = Path(subdir)
            captured = {}
            try:
                self.solve(tmp, stream, log, gpu, captured)
            except Exception:
                shutil.copytree(tmp, log.failure)
                (log.failure / "request.txt").write_bytes(stream)
                for key, arrays in captured.items():
                    for i, values in enumerate(arrays):
                        (log.failure / f"{key}-{i}.bin").write_bytes(values.tobytes())
                raise

    def solve(self, tmp, stream, log, gpu, captured):
        raw, ns = collect.command(self.prepare, str(H), tmp, stdin=stream)
        model = (str(H), str(self.b), tmp / "rows.bin", tmp / "tail.bin")
        x = collect.doubles(model[2], 10 * H * self.b)
        y = collect.doubles(model[3], 3 * self.b)
        self.check("rows", x)
        self.check("tail", y)
        self.check("initial", collect.doubles(tmp / "initial.bin", self.b))
        log.emit(
            "model",
            **self.key,
            request=sha256(stream).hexdigest(),
            wall_ns=ns,
            data=collect.rows(raw),
            inputs=self.seen,
        )
        for cycle, slot, spec in schedules():
            start = clock()
            meta, answers = measure(gpu, H, self.b, self.page, cycle, spec, x, y)
            finish = clock()
            log.emit(
                "device",
                **self.key,
                cycle=cycle,
                slot=slot,
                method=spec.method,
                start_ns=start,
                end_ns=finish,
                **meta,
            )
            captured["current"] = (answers,)
            self.check(spec.method, answers)
            del captured["current"], answers
        start = clock()
        details = audit(gpu, x, y, captured)
        log.emit("checks", **self.key, answers=details, wall_ns=clock() - start)
        verify(details, self.b, self.seen["full"], self.seen["newton"])
        captured.clear()
        self.processor(log, model)
        log.emit("done", **self.key, digests=self.seen, prefixes=self.book)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("key", type=Path)
    args = parser.parse_args()
    key = args.key.read_bytes()
    commitment = sha256(key).hexdigest()
    committed(commitment)
    cases = requests(key)
    binaries, env = collect.inputs(args.binaries.resolve())
    require(len(env["affinity"]) == 1, "pin collection to one core")
    locked = lock()
    args.out.mkdir()
    with ExitStack() as stack:
        log = Log(stack, args.out)
        log.emit("start", start_ns=clock(), **env, local=locked, commitment=commitment)
        stack.enter_context(telemetry(args.out / "telemetry.csv"))
        start = clock()
        gpu = stack.enter_context(device())
        log.emit("ready", wall_ns=clock() - start, info=gpu.info)
        require("--fmad=false" in gpu.info["options"], "implicit contraction")
        book = {}
        for k, p, b in order():
            trial = Screen(H, b, p, binaries, book.setdefault((k, p), {}))
            trial.key["cohort"] = k
            trial.run(log, gpu, cases[k, p, b], args.out.parent)
        require(
            collect.inputs(args.binaries.resolve())[1] == env and lock() == locked,
            "collection input changed",
        )
        log.emit("end", end_ns=clock(), info=gpu.info)


if __name__ == "__main__":
    main()
