"""Compare two Rust supervised workers on squared loss or review a saved CPU run."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import subprocess
from itertools import product
from pathlib import Path
from statistics import median

ARCHIVE = Path(__file__).with_name("cpu.csv")
RAW_SHA256 = "06d97c6dca814b235bda059aded71020af570daa56b3d8f5c2719d1a422f6940"
SHAPES = (
    (1, 12, 7, 3),
    (17, 12, 31, 3),
    (128, 32, 128, 8),
    (11, 9, 23, 2),
    (4, 124, 63, 31),
)
SEEDS = range(460, 472)
FIELDS = (
    "batch",
    "width",
    "hidden",
    "outputs",
    "group",
    "seed",
    "first",
    "before_hash",
    "after_hash",
    "before",
    "after",
)
REQUESTS = ([33, 4, False], [33, 41, True], [129, 1, True])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    order = random.Random(276)
    cells = list(product(SHAPES, (False, True)))
    for i, seed in enumerate(SEEDS):
        order.shuffle(cells)
        for shape, group in cells:
            yield shape, group, seed, i % 2


def vector(values, n):
    require(
        len(values) == n
        and all(type(x) in (int, float) and math.isfinite(x) for x in values),
        "invalid numerical vector",
    )


def parse(text, spec, backend):
    header, warm, short, long = map(json.loads, text.splitlines())
    reported = header["spec"]
    require(
        {**reported, "group": reported.get("group", False)} == spec,
        "worker changed workload",
    )
    require(
        header["packed_schedule"] is spec["group"] and header["backend"] == backend,
        "wrong worker or boundary",
    )
    require(
        header["build"]["debug_assertions"] is False
        and header["build"]["checked_gradients"] is True,
        "expected a checked release worker",
    )
    batch, d, h, k = spec["shape"]
    size = (d + 1) * h + (h + 1) * k
    vector(header["weights"], size)
    require(
        len(header["train"]) == 16 * batch
        and len(header["eval_x"]) == len(header["eval_y"]) == 512,
        "fixture size",
    )
    for x, t in header["train"]:
        vector(x, d)
        vector(t, k)
    for x, t in zip(header["eval_x"], header["eval_y"], strict=True):
        vector(x, d)
        vector(t, k)
    for report, (steps, count, inspect) in zip(
        (warm, short, long), REQUESTS, strict=True
    ):
        times = report["times_ns"]
        require(
            len(times) == len(report["traces"]) == count
            and all(type(t) is int and t > 0 for t in times),
            "invalid samples",
        )
        for losses in report["traces"]:
            vector(losses, steps)
        if inspect:
            vector(report["params"], size)
            require(len(report["scores"]) == 512, "evaluation size")
            for y in report["scores"]:
                vector(y, k)
    first = short["traces"][0]
    require(all(t == first for t in short["traces"]), "33-step repeats differ")
    require(long["traces"][0][:33] == first, "129-step prefix differs")
    # Keep exactly the field order and compact Python serialization of the run.
    data = (
        header["weights"],
        header["train"],
        header["eval_x"],
        header["eval_y"],
        short["params"],
        short["scores"],
        first,
        long["params"],
        long["scores"],
        long["traces"][0],
    )
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    return short["times_ns"], hashlib.sha256(raw).hexdigest()


def run(path, workers, backend, timeout):
    programs = [p.resolve(strict=True) for p in workers]
    for label, p in zip(("before", "after"), programs, strict=True):
        with p.open("rb") as f:
            print(label, hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
    with path.open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(FIELDS)
        for shape, group, seed, first in schedule():
            spec = {
                "objective": "mse",
                "seed": seed,
                "shape": list(shape),
                "rate": 0.004,
                "group": group,
            }
            message = "".join(json.dumps(x) + "\n" for x in (spec, *REQUESTS))
            result = {}
            for i in (first, 1 - first):
                response = subprocess.run(
                    [programs[i]],
                    input=message,
                    text=True,
                    stdout=subprocess.PIPE,
                    check=True,
                    timeout=timeout,
                )
                result[i] = parse(response.stdout, spec, backend)
            (a, x), (b, y) = result[0], result[1]
            writer.writerow(
                [
                    *shape,
                    int(group),
                    seed,
                    first,
                    x,
                    y,
                    " ".join(map(str, a)),
                    " ".join(map(str, b)),
                ]
            )
            output.flush()


def summary(path):
    data = path.read_text(encoding="ascii")
    if path.resolve() == ARCHIVE.resolve():
        # Git stores LF. The capture used csv.writer's default CRLF.
        require(
            hashlib.sha256(data.replace("\n", "\r\n").encode()).hexdigest()
            == RAW_SHA256,
            "archive digest",
        )
    reader = csv.reader(io.StringIO(data), strict=True)
    require(tuple(next(reader)) == FIELDS, "unexpected header")
    cells = {case: [] for case in product(SHAPES, (False, True))}
    traces = {}
    for row, (shape, group, seed, first) in zip(reader, schedule(), strict=True):
        require(
            len(row) == len(FIELDS)
            and row[:7] == list(map(str, (*shape, int(group), seed, first))),
            "missing, reordered, or changed pair",
        )
        a, b = row[7:9]
        require(
            re.fullmatch("[0-9a-f]{64}", a) and a == b,
            f"worker mismatch at {shape}, group={group}, seed={seed}",
        )
        require(
            traces.setdefault((shape, seed), a) == a,
            f"step and group disagree at {shape}, seed={seed}",
        )
        times = [sorted(map(int, field.split())) for field in row[9:]]
        require(
            all(len(v) == 41 and v[0] > 0 for v in times),
            "missing or nonpositive timing",
        )
        # The 21st value is the median and the 39th is the nearest-rank P95.
        old, new = times
        cells[shape, group].append(
            tuple((old[j], new[j], new[j] / old[j]) for j in (20, 38))
        )
    require(len(set(traces.values())) == 60, "duplicate digest across shapes or seeds")
    return cells


def table(cells):
    lines = [
        "| Shape | Wait | P50 in Milliseconds | P50 Ratio and Range | Wins | P95 in Milliseconds | P95 Ratio and Range | Wins |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (shape, group), pairs in cells.items():
        cells_out = [" × ".join(map(str, shape)), "Group" if group else "Step"]
        for values in zip(*pairs, strict=True):
            old, new, ratios = zip(*values, strict=True)
            cells_out.extend(
                [
                    f"{median(old) / 1e6:.3f} / {median(new) / 1e6:.3f}",
                    f"{median(ratios):.4f} [{min(ratios):.3f}, {max(ratios):.3f}]",
                    str(sum(x < 1 for x in ratios)),
                ]
            )
        lines.append("| " + " | ".join(cells_out) + " |")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "file", type=Path, nargs="?", help="new or saved CSV, default cpu.csv"
    )
    cli.add_argument(
        "--run",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="launch each worker once per pair",
    )
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    cli.add_argument("--timeout", type=int, default=50, help="seconds per worker")
    cli.add_argument("--readme", type=Path, help="check the table against a document")
    args = cli.parse_args()
    if args.run:
        if not args.file or args.timeout < 1:
            cli.error("--run requires a new CSV path and positive timeout")
        run(args.file, args.run, args.backend, args.timeout)
    cells = summary(args.file or ARCHIVE)
    rendered = table(cells)
    if args.readme:
        require(rendered in args.readme.read_text(), "table differs from archive")
    print(rendered)
    for i, name in enumerate(("P50", "P95")):
        ratios = [
            (p[i][2], seed, cell)
            for cell, rows in cells.items()
            for seed, p in zip(SEEDS, rows, strict=True)
        ]
        print(
            name,
            sum(x < 1 for x, *_ in ratios),
            "/",
            len(ratios),
            "lower, max ratio / seed / (shape,group)",
            max(ratios),
        )
        for cell, rows in cells.items():
            first, second = (median(p[i][2] for p in rows[j::2]) for j in (0, 1))
            print(cell, "AB / BA", round(first, 4), round(second, 4))


if __name__ == "__main__":
    main()
