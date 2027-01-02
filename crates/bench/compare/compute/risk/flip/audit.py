"""Decode counts and outcomes separately from Rust's allocation replay."""

from collections import defaultdict, namedtuple

from analysis import Score, coverage, diagnose, reach, require

from assemble import SELECT

BANDS = ("Cliff", "CliffNoisy", "Rare", "Middle", "Delayed", "Shift", "Ledge")
LABELS = ("U", "F", "Oa", "Local", "Flip", "Both", "Watch", "WatchFlip")
BILL = [
    "phase",
    "cap",
    "method",
    "tasks",
    "calls",
    "extra",
    "initial",
    "graph",
    "local",
    "urgent",
    "menus",
    "tests",
    "flips",
    "assigned",
    "scans",
    "edits",
]
Record = namedtuple("Record", (*Score._fields, "group", "assigned"))


def exposure(policy, p, bank):
    n = len(policy)
    graph = [set() for _ in range(n + 1)]
    seen = set()
    for j in range(n * p):
        s, a = divmod(j, p)
        for event in bank[8 * j : 8 * j + 2]:
            if event >= 64:
                seen.add(s)
            if a == int(policy[s]):
                graph[s].add(event % 64)
    if not seen:
        return "none"
    return "active" if seen & reach(graph, 36 if n == 37 else 0) else "outside"


def decode(text, phase, count):
    selection = phase in SELECT
    width = 5 if selection else 7
    keys = (
        [(cap, "F", str(j)) for cap in (4, 2) for j in range(9)]
        if selection
        else [(0, "B", "")] + [(cap, m, "") for cap in (4, 2) for m in LABELS]
    )
    stream = iter(text.splitlines())
    bills = defaultdict(lambda: [0] * 13)
    banks = []
    data = defaultdict(list)
    for i in range(count * width):
        line = next(stream)
        index, level, raw = line.split()
        banks.append(line)
        band = i % width
        n, p = (37, 4) if band in (0, 1, 6) else (18, 3)
        bank = bytes.fromhex(raw.decode())
        k = n * p
        require(
            int(index) == i
            and len(bank) == 8 * k
            and (float(level) < 0) == (band >= 5),
            "bank",
        )
        group = "select"
        observed = {}
        for cap, name, serial in keys:
            fields = next(stream).decode().split()
            graph_ledger = list(map(int, fields[:8]))
            (
                c,
                label,
                order,
                calls,
                missing,
                scans,
                edits,
                zero,
                trace,
                policy,
                *values,
            ) = fields[8:]
            require(
                (cap, name) == (int(c), label)
                and (not serial or order == serial)
                and len(policy) == n
                and zero == "0",
                "policy label",
            )
            if name == "B":
                group = exposure(policy, p, bank)
            paid = bytes.fromhex(trace[1:])
            counts = [2] * k
            for j in paid:
                counts[j] += 1
            require(
                trace[0] == "."
                and max(counts) <= 8
                and int(calls) == sum(counts)
                and len(paid) == ((k + cap - 1) // cap if cap else 0),
                "call budget",
            )
            if paid not in observed:
                observed[paid] = n + 1 - len(coverage(n, bank, counts))
            require(observed[paid] == int(missing), "unpaid route")
            row = Record(
                *map(int, (calls, missing, scans, edits, zero, *values[:3])),
                *map(float, values[3:]),
                group,
                graph_ledger[7],
            )
            truth = (
                diagnose(policy)
                if n == 37
                else ("2" in policy, "2" in policy, policy[0] == "2")
            )
            require(row[5:8] == truth and (row.missing or not row.trap), "support")
            require(
                0 < -row.reward - 99 * (row.fall + row.repeat) <= 64 + 1e-7,
                "expected lookups",
            )
            start = 6 * p if name in ("Local", "Flip") else 0
            steps = len(paid) - start
            expected = (
                n + steps - 1
                if name in ("Local", "Flip", "Watch", "WatchFlip") and steps > 0
                else 0
            )
            require(
                graph_ledger[4] == expected
                and graph_ledger[6] <= graph_ledger[5] <= expected
                and row.assigned <= max(0, steps),
                "recheck counts",
            )
            tag = name + serial
            data[cap, tag].append(row)
            bill = bills[phase, cap, tag]
            for j, cost in enumerate(
                [1, row.calls, len(paid), *graph_ledger, row.scans, row.edits]
            ):
                bill[j] += cost
    require(
        next(stream, None) is None
        and all(len(r) == width * count for r in data.values()),
        "trailing samples",
    )
    return data, b"\n".join(banks) + b"\n", [(*k, *v) for k, v in sorted(bills.items())]
