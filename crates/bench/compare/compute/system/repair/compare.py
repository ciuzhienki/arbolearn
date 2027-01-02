"""Paired comparisons of training reports, state fields, and first label changes."""

import math
import sys
from statistics import median

from read import require, words
from run import BASE

sys.path.insert(1, str(BASE))
from metrics import timing, upper


def exact(improved, harmed):
    """Correct the exact two-sided paired test for all four tasks."""
    n = improved + harmed
    k = min(improved, harmed)
    require(k >= 0, "negative count")
    return min(1.0, 8 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n)


def mismatches(pairs, index):
    return [a.arms[index].outcome() != b.arms[index].outcome() for a, b in pairs]


def primary(pairs, panel):
    for a, b in pairs:
        a.matched(b)
    native = mismatches(pairs, 0)
    guarded = mismatches(pairs, 3)
    good = sum(n and not g for n, g in zip(native, guarded, strict=True))
    bad = sum(g and not n for n, g in zip(native, guarded, strict=True))
    count, remaining = sum(native), sum(guarded)
    result = [
        len(pairs),
        sum(bool(x.witness) for x, _ in pairs),
        sum(len(x.witness) for x, _ in pairs),
        count,
        remaining,
        good,
        bad,
        count - good,
    ]
    if panel != "AB":
        return [*result, "-", "-", "-"]
    require(
        len(pairs) == 32 and [x.panel for x, _ in pairs] == ["A"] * 16 + ["B"] * 16,
        "blind panel order",
    )
    p = exact(good, bad)
    passed = any(native[:16]) and any(native[16:]) and not remaining and p <= 0.05
    return [
        *result,
        p,
        upper(remaining, cells=4),
        "supported" if passed else "unresolved",
    ]


def delta(a, b):
    return abs(words(a, 1)[0] - words(b, 1)[0])


def outcomes(pairs, index, other=None):
    fields = [0] * 8
    decisions = changed = divergent = 0
    largest = 0.0
    for left, right in pairs:
        a, b = left.arms[index], right.arms[index if other is None else other]
        divergent += a.outcome() != b.outcome()
        for x, y in zip(a.loss, b.loss, strict=True):
            if x != y:
                changed += 1
                largest = max(largest, delta(x, y))
        for i, (x, y) in enumerate(zip(a.cut + a.end, b.cut + b.end, strict=True)):
            fields[i] += x != y
        decisions += sum(x != y for x, y in zip(a.choices, b.choices, strict=True))
    return [
        len(pairs),
        divergent,
        changed,
        largest,
        *fields,
        decisions,
    ]


def first(pairs):
    """Find the first difference on the detached control, before divergence can accumulate."""
    affected = single = terminal = paired = early = losses = 0
    diff = 0.0
    rows = []
    for a, b in pairs:
        a.matched(b)
        head = loss = 0
        for step in range(1, 65):
            left, right = a.arms[2].labels[step], b.arms[2].labels[step]
            if left != right:
                head = head or step
                diff = max(
                    diff, *(delta(x, y) for x, y in zip(left, right, strict=True))
                )
            if a.arms[0].loss[step - 1] != b.arms[0].loss[step - 1]:
                loss = loss or step
        losses += bool(loss)
        early += bool(loss and (not head or loss < head))
        if not head:
            continue
        affected += 1
        if head not in a.witness:
            continue
        single += 1
        left = a.witness[head]
        right = b.witness[head]
        terminal += left[1] == right[0]
        paired += left[2] == right[0]
        rows.append(
            [
                a.panel,
                a.seed,
                head,
                loss,
                *left[:3],
                right[0],
                a.arms[0].loss[head - 1],
                b.arms[0].loss[head - 1],
            ]
        )
    return [len(pairs), affected, single, terminal, paired, losses, early, diff], rows


def cost(cases):
    live = sum(m.bit_count() for case in cases for m in case.masks)
    count = sum(len(case.witness) for case in cases)
    resumed = sum(step > 31 for case in cases for step in case.witness)
    terminal = paired = bound = 0
    for case in cases:
        for regular, dummy, extra, _ in case.witness.values():
            terminal += regular != dummy
            paired += regular != extra
            bound = max(bound, delta(regular, extra))
    reset = sum(arm.reset for case in cases for arm in case.arms)
    tail = sum(arm.tail for case in cases for arm in case.arms)
    size = sum(
        arm.checkpoint for case in cases for i, arm in enumerate(case.arms) if i != 1
    )
    witness = sum(c.witness_time for c in cases)
    fit = [sum(c.times[i] for c in cases) for i in range(4)]
    elapsed = sum(c.elapsed for c in cases)
    return [
        len(cases),
        live,
        count,
        resumed,
        terminal,
        paired,
        bound,
        *fit,
        reset,
        tail,
        size,
        witness,
        elapsed - sum(fit) - reset - tail - witness,
        elapsed,
    ]


def paired_time(cases, index, eligible):
    estimate = timing(cases, index, eligible)
    # The paired interval helper assumes 256 calls per arm. Here each arm fits 64 updates.
    estimate[1] = median((case.times[0] + case.times[1]) / 128 for case in cases)
    estimate[2] = median(case.times[index] / 64 for case in cases)
    ratios = [2 * c.times[index] / sum(c.times[:2]) for c in cases]
    direct = [c.times[3] / c.times[2] for c in cases]
    return [*estimate, min(ratios), max(ratios), median(direct) if index == 3 else "-"]
