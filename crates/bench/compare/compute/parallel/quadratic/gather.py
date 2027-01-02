"""Collect scalar control decisions without the scoring code."""
# usage: gather.py --worker FILE --dest DIR --stage STAGE --reveal FILE [--first N] [--stop N]

import argparse
import gzip
import json
import platform
import resource
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

from plans import CHEAP, FRESH, HERE, PYTHON, RUST, aliases, python, rust
from plant import BUDGETS, STAGES, Model, cases, require

RUNTIME = (
    "gather.py",
    "plans.py",
    "two.py",
    "plant.py",
    "protocol.md",
    "commitments.json",
    "../paths/pmcts.py",
)


def sha(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def runtime():
    return sha(encode({f: sha((HERE / f).read_bytes()) for f in RUNTIME}))


def checked(stage, text):
    salt = bytes.fromhex(text)
    hashes = json.loads((HERE / "commitments.json").read_bytes())
    require(
        stage in STAGES
        and len(salt) == 16
        and len(set(hashes.values())) == 4
        and sha(salt) == hashes[stage],
        "stage salt",
    )
    return salt


def measure(worker, i, c):
    model = Model(c)
    root = model.menu(model.start(), c.key)
    cheap = {m: python(c, root.actions, 0, m) for m in CHEAP}
    groups = []
    for b in BUDGETS:

        def order(m, b=b):
            return sha(encode((c, b, m)))

        native = dict(rust(worker, c, root, b, sorted(RUST, key=order)))
        names = set(PYTHON + (FRESH if c.noisy else ())) - set(aliases(c))
        groups.append(
            {
                **native,
                **{m: python(c, root.actions, b, m) for m in sorted(names, key=order)},
            }
        )
    return i, c, root.actions, cheap, groups


def collect(binary, path, salt, first, stop):
    with (
        path.open("xb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
        ) as out,
        subprocess.Popen(
            [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as worker,
    ):
        for i in range(first, stop):
            for c in cases(salt, i):
                out.write(encode(measure(worker, i, c)))
        worker.stdin.close()
        require(worker.stdout.read() == "" and worker.wait() == 0, "worker failed")


def gather(binary, folder, salt, stage, first, stop):
    require(0 <= first < stop <= STAGES[stage], "block range")
    key = f"{stage}-{first}-{stop}"
    record = folder / (key + ".jsonl.gz")
    worker = sha(binary.read_bytes())
    code = runtime()
    version = (HERE / "freeze.json").read_bytes()
    lock = json.loads(version)
    require(code == lock["runtime"] and worker == lock["worker"], "collector changed")
    selection = None
    if stage == "validation":
        raw = (HERE / "selection.json").read_bytes()
        require(json.loads(raw)["freeze"] == sha(version), "selection mismatch")
        selection = sha(raw)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start, own = time.monotonic_ns(), time.process_time_ns()
    collect(binary, record, salt, first, stop)
    elapsed, cpu = time.monotonic_ns() - start, time.process_time_ns() - own
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    child = round(
        1e9 * (after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime)
    )
    require(
        runtime() == code and sha(binary.read_bytes()) == worker,
        "changed during collection",
    )
    header = {
        "stage": stage,
        "first": first,
        "stop": stop,
        "selection": selection,
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "runtime": code,
        "worker": worker,
        "freeze": sha(version),
        "elapsed_ns": elapsed,
        "cpu_ns": cpu,
        "worker_ns": child,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "worker_kib": after.ru_maxrss,
        "sha256": sha(record.read_bytes()),
    }
    with (folder / (key + ".json")).open("xb") as stream:
        stream.write(encode(header))
    return header


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--stage", choices=STAGES, required=True)
    cli.add_argument("--reveal", type=Path, required=True)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--stop", type=int)
    a = cli.parse_args()
    require(
        platform.system() == "Linux" and sys.version_info >= (3, 11),
        "Python 3.11+ on Linux",
    )
    a.dest.mkdir(parents=True, exist_ok=True)
    salt = checked(a.stage, a.reveal.read_text().strip())
    stop = STAGES[a.stage] if a.stop is None else a.stop
    print(json.dumps(gather(a.worker.resolve(), a.dest, salt, a.stage, a.first, stop)))
