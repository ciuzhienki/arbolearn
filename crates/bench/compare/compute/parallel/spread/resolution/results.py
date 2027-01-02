"""Recompute the separate trial on timer resolution and crossed schedules."""

import csv
import json
import re
from collections import defaultdict
from fractions import Fraction
from math import prod
from statistics import median

from ledger import ceil, number
from scores import adjust, table, tail
from slate import CASES, GUARDS, PRIMARY, ROUNDS, digest, require

from .run import ALL, DIR, SHORT, keys, requests


def validate_grid(fields, job, arm):
    rows, a, _, _, pattern = job.shape
    project = job.mode == "fresh"
    old = arm in (63, 64) or project and arm == 1
    reader_old = arm in (63, 64, 32)
    first, second = [[number(n) for n in col.split(",")] for col in fields]
    require(len(first) == len(second) == 5 and first[2] > 0, "bad grid")
    sm = first[2]
    automatic = min(32, ceil(rows, 2 * sm))
    packed = 4 if arm == 4 else automatic
    width = 32 if arm == 32 and not project else packed

    def grid(original, w):
        return [1, rows, sm, ceil(rows, 64 if original else w), 64 if original else 32]

    require(first == grid(old, width), "wrong search launch")
    read = grid(reader_old, packed) if project and pattern != "one" else [0] * 5
    require(second == read, "wrong read launch")
    return sm, 4 + rows * (a + 2) if project else rows + 1


def parse(text, entries):
    data = {}
    sms = set()
    lines = csv.reader(text.splitlines(), delimiter="\t", strict=True)
    require(
        next(lines, None)
        == ["case", "task", "index", "arm", "tree", "read", "words", "checksum", "ns"],
        "header",
    )
    for job, reps in entries:
        k = job.name, job.mode
        require(k not in data, f"duplicate {k}")
        schedules = data[k] = defaultdict(list)
        times = {}
        checksum = None
        for i, arm in enumerate(job.arms):
            row = next(lines, [])
            require(
                len(row) == 9 and row[:4] == [*k, str(i), str(arm)],
                f"missing observation {k} {i}",
            )
            sm, count = validate_grid(row[4:6], job, arm)
            sms.add(sm)
            if checksum is None:
                checksum = row[7]
            require(
                row[6:8] == [str(count), checksum]
                and re.fullmatch("[0-9a-f]{16}", checksum),
                f"different outputs {k} {arm}",
            )
            elapsed = [number(x) for x in row[8].split(",")]
            require(
                len(elapsed) == reps and min(elapsed) > 0, f"wrong series length {k}"
            )
            schedules[arm].extend(elapsed)
            times[arm] = times.get(arm, 0) + sum(elapsed)
        data[k] = (dict(schedules), times, checksum)
    require(len(sms) == 1 and not list(lines), "incomplete grid or extra records")
    return data


def read(root, panel, key):
    folder = root / panel
    meta = json.loads((folder / "machine.json").read_text())
    jobs = list(requests(key))
    order = digest("".join(p.line() for p in jobs).encode())
    elapsed = meta.pop("elapsed_ns")
    require(
        meta.pop("section") == panel and meta.pop("jobs") == order,
        "wrong request stream",
    )
    require(len(elapsed) == 1 and elapsed[0] > 0, "missing duration")
    data = parse((folder / "observations.tsv").read_text(), jobs)
    return data, meta, elapsed


def ratio(data, i, c, t, arm, base):
    times = data[(f"{i:02d}-{c}", t)][1]
    return Fraction(times[arm], times[base])


def combine(data, task, cases, arm, base):
    joint = [
        prod(ratio(data, i, c, task, arm, base) for c in cases) for i in range(ROUNDS)
    ]
    return joint, sorted(float(v) ** (1 / len(cases)) for v in joint)


def maximum(data, task, cases, arm, base):
    return max(
        sorted(ratio(data, i, c, task, arm, base) for i in range(ROUNDS))[16]
        for c in cases
    )


def tests(results):
    checks = []
    pvalues = []
    for panel, data in results.items():
        for name in ("play", "fresh", "read"):
            task = "fresh" if name == "read" else name
            arm = int(name == "read")
            fixed = 1.0 if arm else median(combine(data, task, CASES, 0, 4)[1])
            groups = [
                ("main", PRIMARY, "0.90"),
                ("guard", GUARDS, "1.08"),
                ("short", SHORT, "1.08"),
            ]
            if arm:
                groups = [
                    ("main", PRIMARY, "1.00"),
                    ("guard", [c for c in GUARDS if c != "Short"], "1.08"),
                ]
            for label, group, limit in groups:
                products, values = combine(data, task, group, arm, 64)
                wins = sum(v < Fraction(limit) ** len(group) for v in products)
                bound = maximum(data, task, group, arm, 64)
                duplicate = median(combine(data, task, group, 63, 64)[1])
                twin = (
                    median(combine(data, task, group, 1, 0)[1])
                    if task == "play"
                    else 1.0
                )
                pvalues.append(tail(wins))
                checks.append(
                    [
                        panel,
                        name,
                        label,
                        limit,
                        wins,
                        float(pvalues[-1]),
                        None,
                        values[6],
                        median(values),
                        values[17],
                        bound,
                        duplicate,
                        twin,
                        fixed,
                    ]
                )
    for row, p in zip(checks, adjust(pvalues), strict=True):
        row[6] = p
    require(len(checks) == 16, "missing test")
    return checks


def quantile(values):
    return sorted(values)[ceil(95 * len(values), 100) - 1]


def detail(data, panel, task, c):
    def clocks(arm):
        return [
            ns for i in range(ROUNDS) for ns in data[(f"{i:02d}-{c}", task)][0][arm]
        ]

    def stats(arm, ref):
        vs = sorted(float(ratio(data, i, c, task, arm, ref)) for i in range(ROUNDS))
        return [median(vs), vs[16], vs[-1]]

    old = clocks(64)
    new = clocks(0)
    return [
        panel,
        c,
        task,
        *ALL[c][:4],
        len(old),
        median(old) / 1000,
        median(new) / 1000,
        quantile(old) / 1000,
        quantile(new) / 1000,
        *stats(0, 64),
        *stats(1, 64 if task == "fresh" else 0),
        *stats(63, 64),
        stats(4, 64)[0],
        stats(32, 64)[0],
    ]


def sensitivity(results):
    """Post hoc simultaneous upper limits. These do not change the frozen tests."""
    comparisons = [
        (s, name, c, task, arm)
        for s in results
        for name, task, arm in (
            ("play", "play", 0),
            ("fresh", "fresh", 0),
            ("read", "fresh", 1),
        )
        for c in dict.fromkeys([*GUARDS, *SHORT])
        if name != "read" or c not in SHORT
    ]
    count = len(comparisons)
    require(count == 70, "missing sensitivity contrasts")
    order = next(i for i in range(1, ROUNDS + 1) if 20 * count * tail(i) <= 1)
    rows = []
    for panel, name, c, task, arm in comparisons:
        pairs = sorted(
            ratio(results[panel], i, c, task, arm, 64) for i in range(ROUNDS)
        )
        rows.append(
            [
                panel,
                name,
                c,
                count,
                order,
                float(tail(order) * count),
                float(pairs[16]),
                float(pairs[order - 1]),
            ]
        )
    return table("panel task case family order error individual simultaneous", rows)


def analyze(root, key_file=DIR / "reveal.txt"):
    results = {}
    times = {}
    machine = None
    for name, key in keys(key_file).items():
        data, meta, elapsed = read(root, name, key)
        if machine is None:
            machine = meta
        require(machine == meta, "changed hardware")
        results[name] = data
        times[name] = elapsed
    rows = tests(results)
    output = {
        "sensitivity": sensitivity(results),
        "follow": table(
            "panel task group limit wins p holm low median high upper duplicate twin fixed",
            [[*row[:10], float(row[10]), *row[11:]] for row in rows],
        ),
        "precision": table(
            "panel case task rows width budget type calls old_us new_us old_p95_us new_p95_us"
            " median upper worst alternate alt_upper alt_worst duplicate dup_upper dup_worst four other",
            [
                detail(data, s, t, c)
                for s, data in results.items()
                for c in ALL
                for t in ("play", "fresh")
            ],
        ),
    }
    passed = {
        t: all(
            r[6] <= 0.05
            and (r[2] == "main" or r[10] < Fraction(11, 10))
            and all(0.95 <= x <= 1 / 0.95 for x in r[11:13])
            and r[13] <= 1
            for r in rows
            if r[1] == t
        )
        for t in ("play", "fresh", "read")
    }
    passed["timers"] = all(
        maximum(data, "play", SHORT, x, y) < Fraction(11, 10)
        for data in results.values()
        for x, y in [(63, 64), (1, 0)]
    )
    return output, passed, times, machine


def compare(first, second):
    for panel, key in keys(DIR / "reveal.txt").items():
        old, _, _ = read(first, panel, key)
        new, _, _ = read(second, panel, key)
        require(
            all(v[2] == new[k][2] for k, v in old.items()), f"changed words in {panel}"
        )
        print(panel, len(old), "sequences matched apart from timing")
