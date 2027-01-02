"""Compute conditional label contrasts, paired choices, and simultaneous limits."""

import math
from statistics import median

from decode import require, words


def upper(k, n=32, cells=8):
    """One-sided binomial upper bound, Bonferroni family for policy events only."""
    require(0 <= k <= n and n > 0 and cells > 0, "binomial denominator")
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1))
        if tail * cells < 0.05:
            hi = p
        else:
            lo = p
    return hi


def rank(n=32, cells=8):
    return max(
        r
        for r in range(1, n + 1)
        if 40 * cells * sum(math.comb(n, j) for j in range(r)) <= 2**n
    )


def gap(values):
    top = sorted(values, reverse=True)
    winner = values.index(top[0])
    if len(top) < 2:
        return winner, math.inf, False
    diff = top[0] - top[1]
    scale = max(1, abs(top[0]), abs(top[1]))
    return winner, diff, diff <= 8 * 2**-23 * scale


def exposed(mask, i):
    """Only live rows in singleton pairs inside a larger live set are exposed."""
    pair = 3 << (i // 2 * 2)
    return mask.bit_count() > 1 and mask & pair == 1 << i


def labels(cases):
    singles = 0
    pair_singles = 0
    n = pair_rows = 0
    padded = changed = other = 0
    worst_pad, worst_pair = 0.0, 0.0
    seeds4, seeds2 = set(), set()
    histogram = [0] * 5
    for case in cases:
        for mask, raw, groups, extension, _ in case.batches:
            m = mask.bit_count()
            histogram[m] += 1
            n += m
            pair_singles += (mask & 3).bit_count() == 1
            pair_singles += (mask >> 2).bit_count() == 1
            for i in range(4):
                k = slice(i * 8, (i + 1) * 8)
                old, new = raw[k], groups[k]
                if exposed(mask, i):
                    pair_rows += 1
                    changed += old != new
                    seeds2.add(case.seed)
                elif old != new:
                    other += 1
                if old != new:
                    worst_pair = max(
                        worst_pair, abs(words(old, 1)[0] - words(new, 1)[0])
                    )
                if extension and mask == 1 << i:
                    singles += 1
                    seeds4.add(case.seed)
                    padded += old != extension[0]
                    worst_pad = max(
                        worst_pad, abs(words(old, 1)[0] - words(extension[0], 1)[0])
                    )
    require(singles == histogram[1] == pair_singles - pair_rows, "exposure count")
    return [
        n,
        *histogram,
        len(seeds4),
        padded,
        worst_pad,
        pair_singles,
        pair_rows,
        len(seeds2),
        changed,
        other,
        worst_pair,
    ]


def policies(cases, reference=None):
    """Use one frozen ordinary call for the reference. Optionally compare CPUs."""
    flags = set()
    samples = near = eligible = 0
    smallest = math.inf
    arms = ("pair", "full", "sum") if reference is None else ("cpu",)
    rows = {arm: [0, 0, 0, 0.0] for arm in arms}
    failures = []
    for case in cases:
        if reference is not None:
            peer = reference[case.seed, case.task]
            case.matched(peer)
            require(len(peer.scores) == len(case.scores), "score count")
        for j, (step, row, raw) in enumerate(case.scores):
            menu = case.menus[row]
            count = len(menu)
            one = raw[: 8 * count]
            base = words(one, count)
            i, margin, close = gap(base)
            smallest = min(margin, smallest)
            near += close
            eligible += count > 1
            samples += 1
            for offset, arm in enumerate(arms, 1):
                if reference is None:
                    other = raw[offset * 8 * count : (offset + 1) * 8 * count]
                else:
                    other_step, other_row, bits = peer.scores[j]
                    require((other_step, other_row) == (step, row), "different readout")
                    other = bits[: 8 * count]
                new = words(other, count)
                change = max(abs(x - y) for x, y in zip(base, new, strict=True))
                result = rows[arm]
                result[0] += one != other
                result[1] += margin <= 2 * change
                result[3] = max(result[3], change)
                k = max(range(count), key=new.__getitem__)
                if i != k:
                    require(margin <= 2 * change, "impossible preference change")
                    result[2] += 1
                    flags.add(case.seed)
                    failures.append(
                        [
                            case.panel,
                            case.seed,
                            step,
                            row,
                            menu[i],
                            menu[k],
                            arm,
                            margin,
                            change,
                        ]
                    )
    common = [samples, eligible, near, smallest, len(flags)]
    return common, rows, failures


def timing(cases, index, eligible):
    require(len(cases) == 32 and index in (2, 3), "timing design")
    require(
        len({c.seed for c in cases}) == 32
        and len({c.task for c in cases}) == 1
        and [c.panel for c in cases] == ["A"] * 16 + ["B"] * 16
        and [c.offset for c in cases] == list(range(16)) * 2,
        "timing order",
    )
    times = [x.times for x in cases]
    controls = [t[1] / t[0] for t in times]
    ratios = [2 * t[index] / (t[0] + t[1]) for t in times]
    a, b = median(ratios[:16]), median(ratios[16:])
    aa, ab = median(controls[:16]), median(controls[16:])
    accepted = eligible and all(0.9 <= v <= 1.1 for v in [aa, ab])
    first, last = min(controls), max(controls)
    ordered = sorted(ratios)
    r = rank()
    low, high = ordered[r - 1], ordered[-r]
    status = "descriptive"
    if accepted:
        status = "material" if min(low, a, b) > 1.1 else "unresolved"
    positions = [
        median(
            ratio
            for case, ratio in zip(cases, ratios, strict=True)
            if (index - case.offset) % 4 == position
        )
        for position in range(4)
    ]
    return [
        status,
        median((t[0] + t[1]) / 512 for t in times),
        median(t[index] / 256 for t in times),
        aa,
        ab,
        first,
        last,
        a,
        b,
        median(ratios),
        low if accepted else "-",
        high if accepted else "-",
        median(t[index] / t[0] for t in times),
        median(t[index] / t[1] for t in times),
        *positions,
    ]
