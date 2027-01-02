"""Validate each frozen task, including reversed timing passes and the paired lookup costs."""

import math
from dataclasses import dataclass

from frozen import BLOCKS, LIVE, NAMES, RATES, READOUT, REPEATS, TASKS, H, L, check


@dataclass
class Loss:
    mse: float
    merged: float
    bias2: float
    worst: float
    case: int
    signed: int
    debt: float
    smallest: float
    largest: float
    gains: list


@dataclass
class Job:
    panel: str
    block: int
    task: str
    roots: int
    slots: int
    calls: int
    paid: int
    endpoints: int
    tickets: int
    max_paid: int
    max_positions: int
    max_list: int
    union: int
    value_mse: float
    max_error: float
    error_case: int
    original: int
    clocks: dict
    targets: dict
    menus: list
    first: tuple
    stamp: str


def numbers(row, convert=int):
    return tuple(map(convert, row.split(",")))


def digest(value):
    check(len(value) == 16 and value == f"{int(value, 16):016x}", "bad row signature")


def method(row, calls):
    (
        _,
        name,
        n,
        mse,
        merged,
        bias2,
        worst,
        index,
        signed,
        debt,
        low,
        high,
        stamp,
        *grid,
    ) = row
    digest(stamp)
    check(
        int(n) == calls and len(grid) == 3 * len(RATES),
        "wrong sample count or step grid",
    )
    check(
        all(
            math.isfinite(float(x))
            for x in (mse, merged, bias2, worst, debt, low, high, *grid)
        ),
        "nonfinite loss",
    )
    gains = [
        (float(grid[i]), int(grid[i + 1]), float(grid[i + 2]))
        for i in range(0, len(grid), 3)
    ]
    s = Loss(
        float(mse),
        float(merged),
        float(bias2),
        float(worst),
        int(index),
        int(signed),
        float(debt),
        float(low),
        float(high),
        gains,
    )
    check(0 <= s.merged <= s.mse + 1e-12 and s.mse <= s.worst + 1e-12, "invalid error")
    check(0 <= s.case < calls and 0 <= s.signed <= calls, "invalid packet index")
    check(
        0 <= s.debt
        and s.smallest >= -s.debt - 1e-12
        and s.smallest <= s.largest <= 1 + s.debt + 1e-11,
        "invalid signed mass",
    )
    check((s.debt > 1e-12) == (s.signed > 0), "wrong debt count")
    check(
        abs(s.merged - (s.mse + (REPEATS - 1) * s.bias2) / REPEATS) < 1e-11,
        "diagonal removal failed",
    )
    check(gains[0] == (0, 0, 0), "nonzero change at zero step")
    for gain, losses, minimum in gains:
        check(
            0 <= losses <= calls
            and (minimum < -1e-12) == (losses > 0)
            and minimum <= gain + 1e-11,
            "bad gain summary",
        )
    if name == "Budget":
        check(s.debt <= (H - L) / H + 1e-11, "debt exceeded")
    elif name != "Signed":
        check(s.signed == 0 and s.debt < 1e-12, "negative probability target")
    if name == "Dense":
        check(s.worst == 0, "oracle mismatch")
    if name == "Prior":
        check(all(x == (0, 0, 0) for x in gains), "prior moved")
    return s


def menus(rows, count, slots):
    check(len(rows) == count, "missing menu")
    values = []
    for j, (_, index, p, m) in enumerate(rows):
        p, m = numbers(p), numbers(m)
        check(
            int(index) == j
            and len(p) == len(m)
            and min(p) > 0
            and sum(p) < 2**64
            and L <= min(m) <= max(m) <= H,
            "invalid menu",
        )
        values.append((p, m))
    check(not count or sum(len(p) for p, _ in values) == slots, "action count mismatch")
    return values


def clocks(rows, job):
    names = READOUT + (LIVE if job.task == "stations" else ())
    check(len(rows) == 4 * len(names), "timing count")
    totals = {}
    passes = {}
    spent = {
        "Full": (job.calls, REPEATS * job.slots),
        "Cache": (job.roots, job.slots),
        "Teacher": (job.calls, job.paid),
        "Record": (job.calls, job.paid),
        "Original": (job.calls, job.original),
    }
    for j, (_, warm, rev, name, elapsed, initial, paid) in enumerate(rows):
        pair = divmod(j // len(names), 2)
        check((int(warm), int(rev)) == pair, "timing pass order")
        passes.setdefault(pair, []).append(name)
        check(
            (int(initial), int(paid)) == spent.get(name, (0, 0)),
            f"wrong rows for {name}",
        )
        ns = int(elapsed)
        check(ns > 0, "invalid clock")
        if pair[0]:
            totals[name] = totals.get(name, 0) + ns
    for warm in range(2):
        order = passes[warm, 0]
        check(
            sorted(order) == sorted(names) and passes[warm, 1] == order[::-1],
            "missing reversed pair",
        )
    # Sum the two opposing runs. The first pair has no weight.
    return totals


def parse(raw, expected):
    check(set(raw) == {"job", "rows"} and raw["job"] == expected, "mismatched job")
    panel, block, task, _ = expected
    grouped = {}
    for line in raw["rows"]:
        tag, *_ = line.split()
        grouped.setdefault(tag, []).append(line.split())
    [work] = grouped.pop("WORK")
    (
        _,
        roots,
        slots,
        stamp,
        calls,
        paid,
        ends,
        tickets,
        maximum,
        positions,
        longest,
        union,
        mse,
        error,
        case,
        draws,
        original,
    ) = work
    digest(stamp)
    digest(draws)
    (first,) = grouped.pop("FIRST")
    _, ids, word, signed, budget = first
    witness = (
        numbers(ids),
        tuple(numbers(x) for x in word.split("/")),
        numbers(signed, float),
        numbers(budget, float),
    )
    roots, slots, calls = map(int, (roots, slots, calls))
    n = 32 if task == "stations" else 48 if panel == "validation" else 96
    check(
        task in TASKS and 0 <= block < BLOCKS and roots == n and calls == n * REPEATS,
        "bad task size",
    )
    data = menus(
        grouped.pop("MENU", []), roots if task == "stations" or not block else 0, slots
    )
    rows = grouped.pop("METHOD")
    check([s[1] for s in rows] == list(NAMES), "missing estimate")
    targets = {s[1]: method(s, calls) for s in rows}
    job = Job(
        panel,
        block,
        task,
        roots,
        slots,
        calls,
        *map(int, (paid, ends, tickets, maximum, positions, longest, union)),
        float(mse),
        float(error),
        int(case),
        int(original),
        {},
        targets,
        data,
        witness,
        stamp,
    )
    check(
        roots <= job.union <= slots
        and calls <= job.paid <= REPEATS * job.union
        and job.union <= job.paid,
        "bad distinct counts",
    )
    check(
        job.paid <= job.endpoints <= min(job.tickets, 8 * job.paid)
        and job.max_paid <= job.max_positions <= 8 * job.max_paid
        and 0 < job.max_list <= job.tickets,
        "invalid compression",
    )
    check(
        0 <= job.value_mse <= job.max_error**2 + 1e-12
        and 0 <= job.max_error <= 2
        and 0 <= job.error_case < calls,
        "invalid scalar errors",
    )
    if task == "stations":
        check(
            slots == 32 * roots
            and calls <= job.original <= REPEATS * slots
            and job.max_paid <= 32,
            "bad network calls",
        )
    else:
        check(job.original == 0, "unexpected evaluation")
    job.clocks = clocks(grouped.pop("TIME"), job)
    check(not grouped, "unknown records")
    return job


def tune(validation):
    """Choose a step separately per workload and target, without peeking at either panel."""
    lines = ["task\tmethod\tstep\tvalidation_gain"]
    by_task = {job.task: job for job in validation}
    check(
        len(validation) == len(by_task) == 2
        and all(j.panel == "validation" for j in validation),
        "wrong calibration jobs",
    )
    for task in TASKS:
        for name in NAMES:
            gains = by_task[task].targets[name].gains
            index = max(range(len(RATES)), key=lambda i: gains[i][0])
            lines.append(f"{task}\t{name}\t{RATES[index]:g}\t{gains[index][0]:.12g}")
    return "\n".join(lines) + "\n"
