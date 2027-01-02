"""Run the registered hardware screen. Use a new directory under archives/lab."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
from array import array
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as clock

from plan import (
    BATCHES,
    HERE,
    HORIZONS,
    PAGES,
    SAMPLES,
    WARM,
    devices,
    digests,
    hosts,
    labels,
    prefix,
    request,
    require,
)
from runtime import device
from samples import measure, telemetry


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def doubles(path, n):
    result = array("d")
    with path.open("rb") as stream:
        result.fromfile(stream, n)
        require(not stream.read(1), "trailing words")
    return result


def command(*args, stdin=b""):
    start = clock()
    text = subprocess.run(args, input=stdin, check=True, stdout=subprocess.PIPE).stdout
    return text, clock() - start


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("ascii")), delimiter="\t"))


class Log:
    def __init__(self, stack, out):
        self.records = stack.enter_context(
            (out / "timing.jsonl").open("x", buffering=1)
        )
        stream = stack.enter_context((out / "quality.tsv.gz").open("xb"))
        self.quality = stack.enter_context(
            gzip.GzipFile(
                fileobj=stream, filename="", mode="wb", compresslevel=3, mtime=0
            )
        )
        self.header = None

    def emit(self, kind, **data):
        print(
            json.dumps({"kind": kind, **data}, separators=(",", ":"), allow_nan=False),
            file=self.records,
        )

    def audit(self, req, model, table, method):
        raw, ns = command(
            req.host, "verify", *model, model[2].with_name("initial.bin"), table
        )
        header, *lines = raw.splitlines()
        if self.header is None:
            self.header = header
            self.quality.write(b"page\tmethod\t" + header + b"\n")
        require(header == self.header and len(lines) == req.b, "incomplete quality")
        for line in lines:
            self.quality.write(f"{req.page}\t{method}\t".encode() + line + b"\n")
        self.emit("audit", **req.key, method=method, wall_ns=ns, digest=digest(table))


class Request:
    def __init__(self, h, b, page, binaries, book):
        self.h, self.b, self.page = h, b, page
        self.key = {"h": h, "b": b, "page": page}
        self.prepare, self.host = binaries
        self.book = book
        self.seen = {}

    def check(self, name, data):
        key = str(self.b)
        if name in self.seen:
            require(self.seen[name] == prefix(data, self.b, self.b), f"{name} changed")
        else:
            if self.b == BATCHES[0]:
                self.book[name] = digests(data, self.b)
            else:
                require(
                    prefix(data, self.b, self.b) == self.book[name][key],
                    f"{name} prefix",
                )
            self.seen[name] = self.book[name][key]

    def hardware(self, log, gpu, model, x, y):
        tmp = model[2].parent
        for cycle, slot, spec in devices():
            mark = clock()
            record, data = measure(gpu, self.h, self.b, self.page, cycle, spec, x, y)
            finish = clock()
            name = spec.method
            log.emit(
                "device",
                **self.key,
                cycle=cycle,
                slot=slot,
                method=name,
                start_ns=mark,
                end_ns=finish,
                **record,
            )
            self.check(name, data)
            if name == "full":
                self.check("root", memoryview(data)[: 6 * self.b])
            if name != "root" and self.b == BATCHES[0] and cycle == 0:
                with (tmp / name).open("xb") as file:
                    data.tofile(file)
            del data
        if self.b == BATCHES[0]:
            for name in ("full", "newton", "jacobi"):
                table = tmp / name
                log.audit(self, model, table, name)
                table.unlink()

    def processor(self, log, model):
        tables = {}
        tmp = model[2].parent
        for name, endpoint in hosts(self.page, self.b):
            path = tmp / (name + "-" + endpoint)
            raw, ns = command(
                self.host,
                "bench",
                *model,
                name,
                endpoint,
                str(WARM),
                str(SAMPLES),
                "1",
                path,
            )
            log.emit(
                "processor",
                **self.key,
                method=name,
                endpoint=endpoint,
                wall_ns=ns,
                data=rows(raw),
                digest=digest(path),
            )
            data = doubles(path, 6 * self.h * self.b)
            self.check(name, data)
            del data
            if name in tables:
                path.unlink()
            else:
                tables[name] = path
        if "four" in tables and self.seen["serial"] != self.seen["four"]:
            log.audit(self, model, tables["four"], "four")

    def run(self, log, gpu, labels, folder):
        print(self.key, flush=True)
        stream = request(labels, self.page, self.b)
        with tempfile.TemporaryDirectory(dir=folder) as subdir:
            tmp = Path(subdir)
            raw, ns = command(self.prepare, str(self.h), tmp, stdin=stream)
            model = (str(self.h), str(self.b), tmp / "rows.bin", tmp / "tail.bin")
            x = doubles(model[2], 10 * self.h * self.b)
            y = doubles(model[3], 3 * self.b)
            self.check("rows", x)
            self.check("tail", y)
            self.check("initial", doubles(tmp / "initial.bin", self.b))
            log.emit(
                "model",
                **self.key,
                request=hashlib.sha256(stream).hexdigest(),
                wall_ns=ns,
                data=rows(raw),
                inputs=self.seen,
            )
            self.hardware(log, gpu, model, x, y)
            del x, y
            self.processor(log, model)
            log.emit(
                "checked",
                **self.key,
                digests=self.seen,
                prefixes=self.book if self.b == BATCHES[0] else {},
            )


def inputs(directory):
    locked = HERE / "sources.sha256"
    for row in locked.read_text().splitlines():
        hash_code, rel = row.split("  ", 1)
        require(digest(HERE / rel) == hash_code, rel)
    binaries = [directory / f for f in ("prepare", "host")]
    return binaries, {
        "lock": digest(locked),
        "binaries": {f.name: digest(f) for f in binaries},
        "python": platform.python_version(),
        "system": platform.system(),
        "arch": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "compiler": command("rustc", "--version")[0].decode().strip(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binaries", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    require(
        sys.byteorder == "little" and array("d").itemsize == 8,
        "expected little-endian f64",
    )
    require(len(os.sched_getaffinity(0)) == 1, "pin to one physical core")
    binaries, environment = inputs(args.binaries.resolve())
    panel = labels()
    args.out.mkdir()
    with ExitStack() as stack:
        log = Log(stack, args.out)
        log.emit("start", start_ns=clock(), **environment)
        stack.enter_context(telemetry(args.out / "telemetry.csv"))
        start = clock()
        gpu = stack.enter_context(device())
        log.emit("ready", wall_ns=clock() - start, info=gpu.info)
        for h in HORIZONS:
            for page in PAGES:
                book = {}
                for b in BATCHES:
                    Request(h, b, page, binaries, book).run(
                        log, gpu, panel, args.out.parent
                    )
        require(
            inputs(args.binaries.resolve())[1] == environment,
            "collection inputs changed",
        )
        log.emit("done", end_ns=clock(), info=gpu.info)


if __name__ == "__main__":
    main()
