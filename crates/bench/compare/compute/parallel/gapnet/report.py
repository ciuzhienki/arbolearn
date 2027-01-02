"""Regenerate the screen or verify the original records without the old model."""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

from check import HERE, read
from matrix import results

ROOT = HERE.parents[5]
REFERENCE = "58f985dab57f0dfba0292f2262b820323d9d66a93d3dcf3369d869497067ef27"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def jobs():
    opening = HERE / "development.seeds"
    assert digest(opening) == (HERE / "seeds.sha256").read_text().strip()
    salt = bytes.fromhex(opening.read_text())
    assert len(salt) == 32
    seen = set()
    for i in range(24):

        def draw(k, j, n, index=i):
            for r in range(64):
                label = f"/{index}/{k}/{j}/{r}".encode()
                x = int.from_bytes(hashlib.sha256(salt + label).digest()[:4], "big")
                if x >= 2**32 % n:
                    return x % n
            raise ValueError("rejection limit")

        def sample(key, n, count):
            order = list(range(n))
            return [order.pop(draw(key, j, n - j)) for j in range(count)]

        seed = 0x73000000 + draw("map", 0, 2**24)
        assert seed not in seen
        seen.add(seed)
        yield [seed, *sample("root", 1024, 32), *sample("order", 16, 16)]


def collect(options, requests):
    path = options.records
    path.mkdir(parents=True, exist_ok=True)
    assert not any(path.iterdir())
    assert digest(options.weights) == REFERENCE
    text = "".join(" ".join(map(str, row)) + "\n" for row in requests)
    t, c = time.monotonic_ns(), time.process_time_ns()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    run = subprocess.run(
        [options.worker.resolve(), path, options.weights],
        input=text.encode(),
        capture_output=True,
        check=True,
    )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    (path / "panel.txt.gz").write_bytes(
        gzip.compress(run.stdout, compresslevel=6, mtime=0)
    )
    info = {
        "wall_ns": time.monotonic_ns() - t,
        "parent_ns": time.process_time_ns() - c,
        "user_s": after.ru_utime - before.ru_utime,
        "system_s": after.ru_stime - before.ru_stime,
        "worker": digest(options.worker),
        "scalar": REFERENCE,
        "python": platform.python_version(),
        "libc": platform.libc_ver(),
        "machine": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "clocks": run.stderr.decode().splitlines(),
    }
    (path / "clock.json").write_text(
        json.dumps(info, sort_keys=True, allow_nan=False) + "\n"
    )


def table(rows):
    def display(x):
        if isinstance(x, float):
            assert math.isfinite(x)
            return f"{x:.12g}"
        return str(x)

    assert all(len(r) == len(rows[0]) for r in rows)
    return "".join("\t".join(map(display, r)) + "\n" for r in rows)


def accounting(clocks):
    out = [
        [
            "method",
            "solved_states",
            "dp_edges",
            "extra_gains",
            "labels",
            "nonfinal_labels",
            "updates",
            "prep_ns",
            "fit_ns",
            "save_ns",
            "load_ns",
        ]
    ]
    prep, raw, gap, load = clocks[:4]
    key, cost = prep.split()
    assert key == "examples"
    names = load.split()
    assert names[0] == "load" and len(names) == 4
    old, m, g = map(int, names[1:])
    # The two objectives share examples. Each row gives a standalone training cost.
    out.append(
        (
            "AN",
            1048576,
            33554432,
            2097152,
            65536,
            57344,
            4096,
            "prior",
            "prior",
            "prior",
            old,
        )
    )
    for expected, line, ns in (("M", raw, m), ("G", gap, g)):
        key, fit, save = line.split()
        assert expected == key and min(old, ns, int(cost), int(fit), int(save)) > 0
        out.append(
            (key, 1048576, 33554432, 1048576, 65536, 57344, 4096, cost, fit, save, ns)
        )
    return out


def run(opt):
    if not __debug__:
        raise ValueError("use Python assertions")
    for entry in (HERE / "source.sha256").read_text().splitlines():
        sha, path = entry.split("  ")
        assert digest(ROOT / path) == sha, path

    def check(key, text):
        file = HERE / key
        if opt.issue and not file.exists():
            with file.open("x") as f:
                f.write(text)
        assert file.read_bytes() == text.encode(), key

    requests = list(jobs())
    folder = opt.records
    if opt.worker:
        collect(opt, requests)
    files = ["M.f32", "G.f32", "panel.txt.gz", "clock.json"]
    sha = "".join(f"{digest(folder / p)}  {p}\n" for p in sorted(files))
    lock = folder / "records.sha256"
    if opt.worker:
        with lock.open("x") as f:
            f.write(sha)
    assert lock.read_text() == sha and {f.name for f in folder.iterdir()} == set(
        files
    ) | {lock.name}
    info = json.loads((folder / "clock.json").read_bytes())
    assert (
        info["scalar"] == REFERENCE
        and min(info["wall_ns"], info["parent_ns"], info["user_s"]) > 0
    )
    assert info["system_s"] >= 0 and len(bytes.fromhex(info["worker"])) == 32
    if opt.worker:
        assert info["worker"] == digest(opt.worker)
    if not opt.retrained:
        check("receipt.sha256", digest(lock) + "\n")
        assert info["worker"] == (HERE / "worker.sha256").read_text().strip()
    start = time.monotonic()
    data = gzip.decompress((folder / "panel.txt.gz").read_bytes())
    check(
        "observations.sha256",
        hashlib.sha256(data).hexdigest()
        + "  panel.txt\n"
        + "".join(f"{digest(folder / p)}  {p}\n" for p in files[:2]),
    )
    clocks = info["clocks"]
    timing = [list(map(int, row.split())) for row in clocks[4:]]
    tables = results(
        *read(iter(data.decode().splitlines()), folder, opt.weights, requests, timing)
    )
    tables["training"] = accounting(clocks)
    for name, rows in tables.items():
        if opt.retrained and name in ("decision", "training", "latency"):
            if name != "latency":
                size = 3 if name == "decision" else 7
                prior = (HERE / (name + ".tsv")).read_text().splitlines()
                for old, new in zip(prior, rows, strict=True):
                    assert old.split("\t")[:size] == list(map(str, new[:size]))
            continue
        check(name + ".tsv", table(rows))
    print(
        f"Checked {len(requests)} maps and 65,536 sampled targets in {time.monotonic() - start:.3f} seconds."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--worker", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--issue", action="store_true")
    cli.add_argument("--retrained", action="store_true")
    options = cli.parse_args()
    assert bool(options.worker) == bool(options.weights)
    assert not options.issue or options.worker
    assert not options.worker or options.issue != options.retrained
    run(options)
