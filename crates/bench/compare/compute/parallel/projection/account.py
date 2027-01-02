"""Check all counters, paired tapes, clocks and a sample of exact conditional values."""

import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F

from flow.exact import sequence as flow
from scope import (
    CENTERS,
    CLOCKS,
    GAINS,
    HISTORY,
    LIVE,
    POLICIES,
    VIEWS,
    H,
    L,
    check,
)
from stages.exact import sequence


def vector(field, parse=int):
    return tuple(map(parse, field.split(",")))


def tsv(names, rows):
    def fmt(x):
        if isinstance(x, float):
            check(math.isfinite(x), "nonfinite table")
            return f"{x:.12g}"
        return str(x)

    return (
        "\n".join(
            [names.replace(" ", "\t"), *("\t".join(map(fmt, row)) for row in rows)]
        )
        + "\n"
    )


def witness(first, truth, gains, verify):
    _, p, m, q, indices, words, subset = first.split()
    p = vector(p)
    m = vector(m)
    q = vector(q, float)
    ids = vector(indices)
    check(len(q) == len(m) == len(p) > 0 and min(p) > 0, "malformed menu")
    check(
        L <= min(m) <= max(m) <= H and all(abs(x) <= 1 for x in q), "reply out of range"
    )
    check(
        tuple(sorted(set(ids))) == ids and min(ids) >= 0 and max(ids) < len(p),
        "paid indices",
    )
    check(tuple(q[i] for i in ids) == vector(subset, float), "misaligned score")
    lists = [vector(w) for w in words.split("/")]
    check(
        len(lists) == 4 and all(lists) and set().union(*lists) == set(range(len(ids))),
        "paid union",
    )
    check(
        all(word.count(i) <= 2 for word in lists for i in set(word)), "extra endpoint"
    )
    num = sum(a * b * c for a, b, c in zip(p, m, q, strict=True))
    den = sum(a * b for a, b in zip(p, m, strict=True))
    prior = sum(a * c for a, c in zip(p, q, strict=True)) / sum(p)
    check(abs(num / den - prior - truth) < 1e-12, "wrong dense gain")
    if not verify:
        return
    paid = {i: m[i] for i in ids}
    for label, oracle, offsets, flags in [
        ("Stages2", sequence, (0,), {"split": True}),
        ("Flow8", flow, range(4), {}),
    ]:
        values = []
        for k in offsets:
            word = [ids[i] for row in lists[k:] + lists[:k] for i in row]
            for tickets in (word, reversed(word)):
                order = tuple(dict.fromkeys(tickets))
                _, delta = oracle(p, L, H, 4, order, paid, **flags)
                values.append(sum(d * F(v) for d, v in zip(delta, q, strict=True)))
        want = sum(values) / len(values)
        check(
            abs(float(want) - gains[label]) < 1e-11,
            f"wrong conditional gain for {label}",
        )


@dataclass
class Policy:
    n: int
    error: float
    gain: float
    regressions: int
    wrong: int
    worst: float
    index: int
    score: float
    drops: int
    tail: float
    case: int
    regret: float
    hit: float
    negative: int
    risk: float


def policy(line, n):
    tag, name, *values = line.split()
    check(
        tag == "POLICY" and all(math.isfinite(float(x)) for x in values),
        "bad policy entry",
    )
    p = Policy(
        *(f(x) for f, x in zip(Policy.__annotations__.values(), values, strict=True))
    )
    check(
        p.n == n and p.error >= 0 and 0 <= p.wrong <= p.regressions <= n,
        "policy losses",
    )
    check(0 <= p.drops <= n and 0 <= p.negative <= n and p.risk >= 0, "policy counts")
    check(
        0 <= p.index < n
        and 0 <= p.case < n
        and -1e-10 <= p.hit <= n + 1e-10
        and p.regret >= -1e-10,
        "policy support",
    )
    check(
        bool(p.regressions) == (p.worst < -1e-12)
        and bool(p.drops) == (p.tail < -1e-12),
        "wrong failure count",
    )
    check(
        p.worst <= p.gain / n + 1e-12 and p.tail <= p.score / n + 1e-12,
        "wrong worst gain",
    )
    if name in ("Reverse", "Forward", "Certified"):
        check(p.regressions == p.negative == 0, "unsafe projected update")
    if name == "Reverse":
        check(p.drops == 0, "reverse update lost score")
    return name, p


@dataclass
class Job:
    panel: str
    block: int
    task: str
    policies: dict
    gains: dict
    truth: list
    clocks: dict
    calls: int
    paid: int
    slots: int
    certified: int
    guarantee: float
    floor: float
    expected: float
    moves: tuple

    def mse(self, label):
        return (
            sum(
                (a - b) ** 2 for a, b in zip(self.gains[label], self.truth, strict=True)
            )
            / self.calls
        )


def timing(rows, requests, paid, roots, online):
    targets = (*CLOCKS, *LIVE) if online else CLOCKS
    check(len(rows) == 4 * len(targets), "missing clock")
    clocks = defaultdict(list)
    for n, line in enumerate(rows):
        tag, r, d, name, ns, calls, count = line.split()
        check(tag == "CLOCK" and name in targets and int(ns) > 0, "invalid clock")
        index, position = divmod(n, len(targets))
        check((int(r), int(d)) == (1 + index // 2, index % 2), "clock order")
        if index % 2:
            check(
                rows[n - 2 * position - 1].split()[3] == name, "asymmetric clock pair"
            )
        want = (requests, paid)
        if name in CLOCKS:
            want = (0, 0)
        if name == "Cache":
            want = (roots, roots * 32)
        if name == "Full":
            want = (requests, requests * 32)
        check((int(calls), int(count)) == want, "missing model work")
        clocks[name].append(int(ns))
    check(
        set(clocks) == set(targets) and all(len(c) == 4 for c in clocks.values()),
        "missing measurements",
    )
    for i in range(4):
        part = rows[i * len(targets) : (i + 1) * len(targets)]
        check({row.split()[3] for row in part} == set(targets), "unbalanced pass")
    return dict(clocks)


def parse(entry, job, *, history=False, exact=False):
    check(entry["job"] == job, "incorrect job")
    panel, block, task, _ = job
    online = task == "stations"
    roots = 32 if online else (48 if panel == "validation" else 96)
    n = roots * (16 if history or panel == "validation" else 4)
    names = HISTORY if history else POLICIES
    rows = entry["rows"]
    policies = dict(policy(line, n) for line in rows[-len(names) :])
    check(tuple(policies) == names, "missing policy")
    if history:
        check(len(rows) == len(names), "wrong history")
        return policies
    head = rows[: -len(names)]
    _, calls, paid, slots, cert, bound, score, worst, lower, expected, moves = head[
        -1
    ].split()
    calls, paid, slots, cert = map(int, (calls, paid, slots, cert))
    bound, score, worst, lower, expected = map(
        float, (bound, score, worst, lower, expected)
    )
    check(
        head[-1].startswith("WORK ")
        and calls == n
        and n <= paid <= slots
        and 0 <= cert <= n,
        "wrong job size",
    )
    check(
        0 <= lower
        and n - 1e-10 <= expected <= slots + 1e-10
        and (not online or slots == n * 32),
        "menu cost",
    )
    check(0 <= bound <= policies["Certified"].gain + 1e-8, "invalid gain certificate")
    moves = vector(moves)
    check(len(moves) == 6 and min(moves) >= 0 and moves[3] == 0, "coupled loss")
    for k in (0, 3):
        check(moves[k + 2] <= moves[k] + moves[k + 1] <= 4 * n, "invalid switches")
    clocks = timing(head[: -n - 2], n, paid, roots, online)
    gains = {name: [] for name in GAINS}
    truth = []
    for line in head[-n - 1 : -1]:
        tag, target, values = line.split()
        truth.append(float(target))
        check(tag == "POINT" and -1e-12 <= truth[-1] <= 2, "bad target")
        for (label, vals), x in zip(gains.items(), vector(values, float), strict=True):
            check(abs(x) <= 2 + 1e-11, "estimate range")
            if label in (
                "Move",
                "Ordered",
                "Pair",
                "Cross",
                "Flow8",
                "Stages2",
                "Stages4",
                "Stages8",
            ):
                check(x >= -1e-12, "negative estimate")
            vals.append(x)
    check(
        abs(sum(truth) - score) < 1e-9 and abs(policies["Dense"].score - score) < 1e-8,
        "wrong score sum",
    )
    check(
        abs(
            max(abs(a - b) for a, b in zip(truth, gains["Stages2"], strict=True))
            - worst
        )
        < 1e-12,
        "wrong worst error",
    )
    check(head[-n - 2].startswith("FIRST "), "missing example")
    witness(
        head[-n - 2],
        truth[0],
        {k: v[0] for k, v in gains.items()},
        exact and block == 0,
    )
    return Job(
        panel,
        block,
        task,
        policies,
        gains,
        truth,
        clocks,
        n,
        paid,
        slots,
        cert,
        bound,
        lower,
        expected,
        moves,
    )


def tune(validation):
    rows = []
    by_task = {}
    for job in sorted(validation, key=lambda j: j.task):
        centers = []
        for n in VIEWS:
            key = min(CENTERS, key=lambda c: job.mse(f"{c}{n}"))
            rows.append((job.task, n, key, CENTERS[key], job.mse(f"{key}{n}")))
            centers.append(CENTERS[key])
        by_task[job.task] = centers
    return by_task, tsv("task views anchor multiplier validation_mse", rows)
