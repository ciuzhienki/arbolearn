"""Collect and read forward differences on the first target interval only."""
# usage: python3 -B projected.py DEST REFERENCE [--worker PROGRAM]

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import monitor
from independent import require, values


def save(folder, worker, jobs):
    from collect import launch, sha

    require(len(os.sched_getaffinity(0)) == 2, "use two host CPUs")
    os.environ.update(RAYON_NUM_THREADS="2", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    fingerprint = sha(worker)
    folder.mkdir()
    print("worker", fingerprint, flush=True)
    name = monitor.idle()
    with monitor.sample(folder / "sensors.csv"):
        for _, tag, spec, _ in jobs:
            row = launch(worker, spec, fingerprint, folder / f"{tag}.err")
            with gzip.open(folder / f"{tag}.json.gz", "xt", compresslevel=2) as writer:
                json.dump(row, writer, allow_nan=False, separators=(",", ":"))
            print("completed", tag, flush=True)
    require(name == monitor.identity() and fingerprint == sha(worker), "changed inputs")


def read(path):
    table = {}
    for line in path.read_text().splitlines():
        if not line.startswith("projection "):
            continue
        _, k, m, start, total, layer, width, method, count, peak, i, a, b = line.split()
        key = int(k), int(layer), method
        rows, cols = int(m), int(width)
        first, left, right = int(i), int(a), int(b)
        bad = int(count)
        require(key not in table and 0 <= bad <= rows * cols, "duplicate or invalid")
        require(
            (bad == 0 and first == -1 and left == right == 0 and float(peak) == 0)
            or (bad and 0 <= first < rows * cols and left != right),
            "first word",
        )
        table[key] = (
            rows,
            cols,
            int(start),
            int(total),
            bad,
            float(peak),
            first,
            left,
            right,
        )
    return table


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def inspect(folder, reference, jobs):
    changed = []
    points = Counter()
    counts = Counter()
    peaks = Counter()
    hits = Counter()
    cells = defaultdict(set)
    for _, tag, spec, _ in jobs:
        fit = load(folder / f"{tag}.json.gz")
        old = load(reference / f"{tag}-candidate.json.gz")
        require(fit["header"]["problem"]["spec"] == spec, "different spec")
        same = values(fit) == values(old)
        if not same:
            changed.append(tag)
        table = read(folder / f"{tag}.err")
        k = spec["sync"]
        methods = ("repeat", "reload", "joined", "view", "pad")
        expected = {
            (i, layer, method)
            for i in range(k)
            for layer in (0, 1)
            for method in methods
        }
        require(table.keys() == expected, "missing or extra projection")
        for layer in (0, 1):
            start = 0
            width = table[0, layer, "repeat"][1]
            total = sum(table[i, layer, "repeat"][0] for i in range(k))
            affected = Counter()
            for i in range(k):
                n = table[i, layer, "repeat"][0]
                for method in methods:
                    rows, cols, offset, length, bad, high, *_ = table[i, layer, method]
                    require(
                        (rows, cols, offset, length) == (n, width, start, total),
                        "shape",
                    )
                    key = layer, method
                    points[key] += n * width
                    counts[key] += bad
                    hits[key] += int(bad > 0)
                    peaks[key] = max(peaks[key], high)
                    if bad:
                        affected[method] += bad
                        cells[key].add(tag)
                        print("change", tag, layer, method, i, *table[i, layer, method])
                start += n
            print(
                "cell",
                tag,
                spec["task"],
                spec["steps"],
                layer,
                width,
                total,
                same,
                dict(affected),
            )
    print("training changed", len(changed), changed)
    for key in sorted(points):
        print(
            "total",
            *key,
            len(cells[key]),
            hits[key],
            points[key],
            counts[key],
            peaks[key],
        )


if __name__ == "__main__":
    from collect import grid

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("--worker", type=Path)
    opts = cli.parse_args()
    jobs = [
        job
        for job in grid("development")
        if job[2]["sync"] == 8 and job[2]["method"] != "returns"
    ]
    require(len(jobs) == 18, "development design")
    if opts.worker:
        save(opts.folder, opts.worker, jobs)
    inspect(opts.folder, opts.reference, jobs)
