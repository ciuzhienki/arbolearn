"""Balanced orders, independent episode checks, and paired block intervals."""

import hashlib
import math
import subprocess
from collections import defaultdict
from itertools import permutations, product
from statistics import median

from study import BANDS, BLIND, CAPS, HERE, RUST, require, table

ORDERS = tuple("".join(p) for p in permutations("012"))
TIMED = ("Primitive", "Suffix", "Guard")
METHODS = ("Original", "Repeat", "Run")
BLOCKS = 144
N = 64


def rank(*x):
    return int.from_bytes(hashlib.sha256(str(x).encode("ascii")).digest()[:8], "little")


def jobs(data, choices, seed, blocks=BLOCKS):
    conditions = list(product(BANDS, CAPS, TIMED, (1, 64)))
    order = {p: sorted(range(blocks), key=lambda j: rank(seed, p, j)) for p in BLIND}
    for index in range(blocks):
        for panel in BLIND:
            i = order[panel][index]
            for b, c, k, e in sorted(conditions, key=lambda x: rank(seed, panel, i, x)):
                rule = "G" + str(choices[c, "G"]) if k == "Guard" else k
                cases = data[panel, b, c][N * i : N * (i + 1)]
                require(len(cases) == N, "missing block")
                execution_seed = rank(seed, panel, i, b) & ((1 << 60) - 1)
                methods = ORDERS[(i + rank(seed, panel, b, c, k, e)) % 6]
                fields = (panel, i, BANDS[b], c, k, e, methods, execution_seed)
                group = [f"{int(x[1] * 2**64)}:{x[2][rule][0]}" for x in cases]
                yield "\t".join(map(str, fields)) + " " + " ".join(group) + "\n"


def build(work):
    binary = work / "timed"
    subprocess.run([*RUST, HERE / "timed.rs", "-o", binary], check=True)
    return binary


def interval(ratios):
    """Invert the two equal binomial tails, adjusting over all 72 Run comparisons."""
    a = sorted(ratios)
    total = 0
    for k in range(len(a)):
        total += math.comb(len(a), k)
        if total * 40 * 72 > 2 ** len(a):
            require(k > 0, "too few paired observations")
            return a[k - 1], a[-k]
    raise ValueError("no order statistic")


def replay(binary, job_file, log):
    with job_file.open("rb") as raw:
        check = subprocess.check_output([binary, "reference"], stdin=raw, text=True)
    cells = defaultdict(list)
    with log.open() as source:
        for recorded, expected in zip(source, check.splitlines(), strict=True):
            x, y = recorded.split(), expected.split()
            require(x[:9] == y[:9], "workload order or trajectory mismatch")
            panel, _block, band, cap, policy, e, order = x[:7]
            tick, *times = map(int, x[9:])
            require(
                len(times) == 3 and min(times) > 100 * tick and tick > 0,
                "invalid timer",
            )
            counts = tuple(map(int, y[9:]))
            cells[band, int(cap), policy, int(e)].append(
                (panel, order, times, counts, tick)
            )
    return summarize(cells)


def summarize(cells):
    time_cols = (
        "band budget policy episodes original_ns repeat_ns run_ns tick_ns shortest_ns"
    )
    pairs = "band budget policy episodes left right ratio panel1 panel2 lo hi group_lo group_hi slower10 status joint"
    count_cols = (
        "band budget policy paths original repeat run repeat_checks run_checks inside"
    )
    amounts, ratios, counts = [time_cols.split()], [pairs.split()], [count_cols.split()]
    require(len(cells) == 36, "missing timing condition")
    for key, rows in sorted(cells.items()):
        for panel in BLIND:
            orders = [row[1] for row in rows if row[0] == panel]
            require(
                all(orders.count(order) == BLOCKS // 6 for order in ORDERS),
                "unbalanced order",
            )
        groups = [x[2] for x in rows]
        amounts.append(
            (
                *key,
                *(median(a) / 4096 for a in zip(*groups, strict=True)),
                max(x[4] for x in rows),
                min(map(min, groups)),
            )
        )
        if key[-1] == 64:
            n = len(rows) * 4096
            count = [x[3] for x in rows]
            require(
                count == [x[3] for x in cells[*key[:3], 1]], "unmatched deployments"
            )
            counts.append(
                (*key[:3], n, *(sum(a) / n for a in zip(*count, strict=True)))
            )
        for a, b in ((2, 0), (2, 1), (1, 0)):
            r = [g[b] / g[a] for g in groups]
            panels = [
                median(v for v, x in zip(r, rows, strict=True) if x[0] == p)
                for p in BLIND
            ]
            lo, hi = interval(r)
            group = interval([median(r[i : i + 4]) for i in range(0, len(r), 4)])
            slow = sum(v < 1 / 1.1 for v in r)
            status = "descriptive" if a == 1 else "unproven"
            if a == 2 and min(lo, *panels) > 1.05:
                status = "pass" if group[0] > 1.05 else "fragile"
            ratios.append(
                (
                    *key,
                    METHODS[a],
                    METHODS[b],
                    median(r),
                    *panels,
                    lo,
                    hi,
                    *group,
                    slow,
                    status,
                )
            )
        tests = [entry[-1] for entry in ratios[-3:-1]]
        joint = (
            "unproven"
            if "unproven" in tests
            else "fragile"
            if "fragile" in tests
            else "pass"
        )
        ratios[-3:] = [
            (*row, joint if row[4] == "Run" else "NA") for row in ratios[-3:]
        ]
    return {
        "times.tsv": table(amounts),
        "paired.tsv": table(ratios),
        "dispatch.tsv": table(counts),
    }
