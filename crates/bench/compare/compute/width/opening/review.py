"""Check the registered block design and recompute the opening results offline."""

import argparse
import hashlib
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MASK = 2**64 - 1
SCHEDULE = {
    "x86": {
        "audit": 10000,
        "sham": 1000000,
        "clock": 2000000,
        "games": 6000000,
        "switch": 8000000,
    },
    "arm": {"audit": 3000000, "sham": 4000000, "clock": 5000000, "matches": 7000000},
}
PLANS = [
    (4, 8, 1),
    (16, 8, 1),
    (16, 16, 1),
    (16, 32, 1),
    (64, 16, 1),
    (64, 32, 1),
    (256, 16, 1),
    (16, 128, 1),
    (16, 16, 1),
    (64, 16, 1),
    (16, 16, 1),
    (16, 16, 1),
    (16, 16, 8),
    (16, 32, 4),
]
MATCHES = [(8, 1), (32, 1), (128, 1), (32, 8), (16, 1)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder, name, *, exact=False):
    expected = set()
    for line in (HERE / name).read_text().splitlines():
        digest, filename = line.split("  ", 1)
        path = folder / filename
        check(path.is_relative_to(folder) and path == path.resolve(), filename)
        check(path.is_file() and path not in expected, filename)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, filename)
        expected.add(path)
    check(expected, name)
    if exact:
        actual = {
            entry
            for entry in folder.rglob("*")
            if entry.is_symlink() or not entry.is_dir()
        }
        check(expected == actual, f"unexpected records in {folder}")


def mix(x):
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def design(base, size, count, blocks):
    for block in range(blocks):

        def key(index, block=block):
            return mix(base ^ (block << 16) ^ index)

        for case in sorted(range(size), key=key):
            start = base + (block * size + case) * count
            yield [case, block, start, count]


def durations(row):
    order, a, b, c, d, digest = row[4:10]
    check(order == mix(row[2] ^ 0x2019124797131213) & 1, "order")
    check(min(a, b, c, d) > 0 and 0 <= digest <= MASK, "clock or checksum")
    outer, inner = a + d, b + c
    return (outer, inner) if order == 0 else (inner, outer)


def parse(path, kind, base):
    audit = kind == "audit"
    game = kind in ("games", "matches", "switch")
    size = 10 if game else 14
    count = 6 if game else (256 if kind == "sham" else 512)
    blocks = 1 if audit else 24
    lines = path.read_text().splitlines()
    check(len(lines) == size * blocks, f"wrong number of rows in {path}")
    pairs = [[] for _ in range(size)]
    words = moves = calls = 0
    plan = design(base, size, count, blocks)
    for line, expected in zip(lines, plan, strict=True):
        row = [int(field) for field in line.split("\t")]
        check(len(row) == (6 if audit else (12 if game else 10)), "width")
        check(row[:4] == expected, f"block schedule in {path}")
        if audit:
            check(row[4] >= count and 0 <= row[5] <= MASK, "transcript")
            words += row[4]
            continue
        pairs[row[0]].append(durations(row))
        if game:
            check(row[10] >= count and row[11] > 0, "match totals")
            moves += row[10]
            calls += row[11]
    elapsed = sum(a + b for case in pairs for a, b in case)
    return pairs, (count * len(lines), words, moves, calls, elapsed)


def interval(logs):
    check(len(logs) == 24, "blocks")
    ordered = sorted(logs)
    return tuple(map(math.exp, (statistics.median(ordered), ordered[6], ordered[17])))


def sign(logs):
    wins = sum(ratio < math.log(0.97) for ratio in logs)
    return wins, sum(math.comb(24, k) for k in range(wins, 25)) / 2**24


def describe(game, i):
    if game:
        visits, packet = MATCHES[i // 2]
        task = "hex" if i % 2 else "othello"
        return task + ("-rollout" if i >= 8 else ""), "-", visits, packet
    label = {8: "uniform", 9: "masked", 10: "reuse", 11: "gumbel"}.get(i, "drawn")
    return label, *PLANS[i]


def tab(rows):
    return "".join(
        "\t".join(f"{x:.9g}" if isinstance(x, float) else str(x) for x in row) + "\n"
        for row in rows
    )


def results(records):
    matrix = [
        [
            "cpu",
            "run",
            "case",
            "task",
            "actions",
            "visits",
            "packet",
            "primary",
            "ref_us",
            "changed_us",
            "ratio",
            "lo",
            "hi",
        ]
    ]
    summary = [
        [
            "cpu",
            "run",
            "ratio",
            "lo",
            "hi",
            "below_097",
            "p",
            "worst_case",
            "worst_ratio",
            "pass",
        ]
    ]
    costs = [["cpu", "run", "starts", "words", "moves", "model_rows", "timed_ns"]]
    for cpu, stages in SCHEDULE.items():
        for run, start in stages.items():
            pairs, counts = parse(records / cpu / f"{run}.tsv", run, start)
            costs.append([cpu, run, *counts])
            if run == "audit":
                continue
            game = len(pairs) == 10
            primary = range(4) if game else range(1, 6)
            logs = [[math.log(b / a) for a, b in case] for case in pairs]
            ratios = []
            for i, case in enumerate(pairs):
                # Two windows per implementation, each timing the same starts.
                divisor = 2 * 1000 * counts[0] // len(pairs) // 24
                times = [
                    statistics.median(column) / divisor
                    for column in zip(*case, strict=True)
                ]
                row = interval(logs[i])
                ratios.append(row[0])
                matrix.append(
                    [cpu, run, i, *describe(game, i), int(i in primary), *times, *row]
                )
            aggregate = [
                statistics.fmean(logs[i][b] for i in primary) for b in range(24)
            ]
            ratio, lo, hi = interval(aggregate)
            worst = max(ratios)
            if run == "sham":
                wins = p = "-"
                passed = abs(ratio - 1) <= 0.02
            else:
                wins, p = sign(aggregate)
                passed = ratio <= 0.97 and p < 0.05 and worst <= 1.03
            summary.append(
                [
                    cpu,
                    run,
                    ratio,
                    lo,
                    hi,
                    wins,
                    p,
                    ratios.index(worst),
                    worst,
                    int(passed),
                ]
            )
    return {
        "summary.tsv": tab(summary),
        "matrix.tsv": tab(matrix),
        "costs.tsv": tab(costs),
    }


def review(records, output=None):
    verify(HERE, "source.sha256")
    for name in ("inputs.sha256", "games.sha256", "switch.sha256"):
        verify(ROOT, name)
    if output is None:
        verify(records, "records.sha256", exact=True)
    else:
        output.mkdir()
    for name, data in results(records).items():
        if output is None:
            check((HERE / name).read_bytes() == data.encode(), name)
        else:
            with (output / name).open("x", encoding="ascii", newline="\n") as stream:
                stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh", type=Path, help="summarize new timings in a new directory"
    )
    args = parser.parse_args()
    review(args.records.absolute(), args.fresh)
    if args.fresh is None:
        print("Verified both architectures and the compiled switch control")
    else:
        print("Computed new results without comparing with the archived timings")
