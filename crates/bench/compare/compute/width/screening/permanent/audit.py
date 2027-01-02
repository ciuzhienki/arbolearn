"""Verify both permanent screening panels and the independent challenge.

Use the raw tables and all three openings. Every decision uses exact ratios.
The additional wider intervals are descriptive and do not enter the gates.
"""

import argparse
import csv
import hashlib
import math
import struct
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from statistics import median
from typing import NamedTuple

HOSTS = ("HW1", "HW4")
LAYOUTS = ("abecd", "bcade", "cdbea", "decab", "eadbc")
CASES = [
    "lake",
    "stock",
    "dispatch",
    "loose",
    "cycle",
    "early",
    "ties",
    "outlier",
    "two",
    "storage",
    "shuffled",
    "thin",
    "cutoff",
    "late",
    "offset",
    "variable",
    "queue",
    "overhaul",
    "fresh",
    "even",
    "alternating",
    "descending",
    "narrow",
    "sparse",
]
PRIMARY = {"stock", "cycle", "queue", "overhaul"}
BLIND = ("radio", "route", "margin", "locate", "three", "edge", "vent", "lease")
APPLICATIONS = {"radio", "route", "locate"}
HEADER = [
    "panel",
    "index",
    "seed",
    "order",
    "case",
    "repeats",
    "layout",
    "observations",
    "states",
    "legal",
    "terms",
    "sweeps",
    "residual",
    "scores",
    "edges",
    "inspect",
    "reads",
    "values",
    "actions",
    "times",
]
OPENINGS = {
    "a": (
        "north.seed",
        "cd2dd7e899f91a7239b51a968ef9e3af027815f0c43538f805814c47fa28a2e8",
    ),
    "b": (
        "south.seed",
        "8f8316f624a3e60535dc81a45e202833bc473eb15affa317319e1ed22a95735a",
    ),
    "blind": (
        "blind/opening.hex",
        "d859bce51637b67d3dc855a659485f02ed403ee8263b937d19b3e139be1f4541",
    ),
}
CONTRASTS = ("B/full", "B/D", "B/C", "E/A")
SLOW, FAST = Fraction(11, 10), Fraction(9, 10)
MASK = 2**64 - 1


def require(ok, details):
    if not ok:
        raise ValueError(details)


def schedules(root):
    seeds = {}
    for panel, (filename, digest) in OPENINGS.items():
        source = (root / filename).read_bytes()
        raw = (
            bytes.fromhex(source.decode("ascii").strip())
            if panel == "blind"
            else source
        )
        require(len(raw) == 32 and hashlib.sha256(raw).hexdigest() == digest, filename)
        for i in range(40 if panel == "blind" else 50):
            h = hashlib.sha256(raw + f"permanent/{i}".encode("ascii")).digest()
            seeds[panel, i] = int.from_bytes(h[:8], "little")
        print("Verified opening", panel, filename, digest)
    require(len(set(seeds.values())) == 140, "seed collision")
    return seeds


def stream(seed):
    # Reconstruct the seeded shuffles from SplitMix64 and xoshiro256++.
    def initial(j):
        x = (seed + (j + 1) * 0x9E3779B97F4A7C15) & MASK
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
        return x ^ (x >> 31)

    def rotate(x, s):
        return ((x << s) | (x >> (64 - s))) & MASK

    a, b, c, d = map(initial, range(4))
    while True:
        yield (a + rotate((a + d) & MASK, 23)) & MASK
        a, b, c, d = a ^ d ^ b, b ^ c ^ a, c ^ a ^ ((b << 17) & MASK), rotate(d ^ b, 45)


def shuffled(seed):
    order = CASES.copy()
    gen = stream(seed)
    for n in range(len(order), 1, -1):
        while True:
            pos, low = divmod(next(gen) * n, 2**64)
            if low >= 2**64 % n:
                break
        order[pos], order[n - 1] = order[n - 1], order[pos]
    return order


def schedule(seeds, blind):
    # Generate the expected order before looking at any clocks.
    layouts = tuple(permutations(BLIND)) if blind else ()
    for (panel, index), seed in seeds.items():
        if (panel == "blind") != blind:
            continue
        cases = layouts[seed % len(layouts)] if blind else shuffled(seed)
        orders = [LAYOUTS[(index + (panel == "b") + j) % 5] for j in range(9)]
        for order, case in enumerate(cases):
            yield panel, index, seed, order, case, orders


def number(word):
    require(len(word) == 16, "hex width")
    x = struct.unpack(">d", bytes.fromhex(word))[0]
    require(math.isfinite(x), "nonfinite bit pattern")
    return x


def check_values(n, residual, values, actions, width=None):
    require(number(residual) >= 0, "residual")
    v, a = values.split(","), actions.split(",")
    require(len(v) == len(a) == n, "value or action count")
    for bits, action in zip(v, a, strict=True):
        number(bits)
        if action == "-":
            require(bits == "0" * 16, "invalid terminal")
        else:
            require(
                action.isdigit() and (width is None or int(action) < width), "action"
            )
    return n - a.count("-")


def work_counts(row):
    states, legal, terms, sweeps = map(int, row[8:12])
    live = check_values(states, row[12], row[17], row[18])
    scores, edges, inside, reads = map(int, row[13:17])
    full = legal * (sweeps + 1)
    all_edges = terms * (sweeps + 1)
    require(0 < live <= legal <= terms and sweeps > 0, "main table")
    require(
        live * (sweeps + 1) <= scores <= full and scores <= edges <= all_edges,
        "score counts",
    )
    require((inside, reads) in [(0, 0), (legal, terms)], "inspection")
    if inside == 0:
        require(scores == full and edges == all_edges, "dense work")
    return scores, full, edges, all_edges, inside, reads


def read_tables(root, blind):
    base = root / "blind" if blind else root
    for host, filename in zip(
        HOSTS, ("packet/records/arm.tsv", "x86.tsv"), strict=True
    ):
        path = base / filename
        raw = path.read_bytes()
        require(raw.endswith(b"\n"), f"truncated {path}")
        lines = raw.decode("ascii").splitlines()
        if not blind:
            require(lines.pop(0).split("\t") == HEADER, "main header")
        require(len(lines) == (320 if blind else 2400), "record count")
        print(
            host,
            path.relative_to(root),
            len(lines),
            "rows SHA256",
            hashlib.sha256(raw).hexdigest(),
        )
        yield lines


def read_pair(root, seeds, blind, details):
    tables = list(read_tables(root, blind))
    ncol = 13 if blind else 19
    stable = hashlib.sha256()
    signatures = defaultdict(set)
    saved = defaultdict(list)
    for planned, left, right in zip(schedule(seeds, blind), *tables, strict=True):
        panel, index, seed, position, case, orders = planned
        location = f"{panel}/{index}/{case}"
        a, b = left.split("\t"), right.split("\t")
        require(len(a) == len(b) == (103 if blind else 20), f"columns {location}")
        require(a[:ncol] == b[:ncol], f"non-clock mismatch {location}")
        stable.update(("\t".join(a[:ncol]) + "\n").encode())
        if blind:
            repeats, work = 1, ()
            require(
                a[:4] == [str(index), str(seed), case, "".join(orders).upper()],
                location,
            )
            states, width, legal, terms = map(int, a[4:8])
            signatures[case].add(a[8])
            live = check_values(states, *a[10:13], width)
            require(0 < live <= legal <= terms and int(a[9]) > 0, "blind table")
            clocks = [row[13:] for row in (a, b)]
        else:
            repeats = 1
            if case in ("dispatch", "thin", "fresh", "even"):
                repeats = 8
            if case in ("loose", "two", "late", "cutoff"):
                repeats = 16
            require(
                a[:7]
                == list(
                    map(str, (panel, index, seed, position, case, repeats, orders[0]))
                ),
                location,
            )
            work = work_counts(a)
            saved[case].append(Fraction(work[1] - work[0], work[1]))
            signature = "\t".join(a[8:13] + a[17:19]).encode()
            signatures[case].add(hashlib.sha256(signature).digest())
            clocks = [row[19].split(",") for row in (a, b)]
        for host, clock in zip(HOSTS, clocks, strict=True):
            require(
                len(clock) == 90 and all(x.isdecimal() and int(x) > 0 for x in clock),
                f"durations {location}",
            )
            yield (
                host,
                panel,
                case,
                index,
                seed,
                repeats,
                orders,
                list(map(int, clock)),
                work,
            )
    print("Non-clock fields match, canonical SHA256", stable.hexdigest())
    if blind:
        require(all(len(signatures[k]) == 40 for k in BLIND), "duplicate models")
    else:
        print(
            "Distinct result signatures and min, median, max fractions of scores omitted",
            file=details,
        )
        for case, series in sorted(saved.items()):
            print(
                case,
                len(signatures[case]),
                *map(fmt, (min(series), median(series), max(series))),
                file=details,
            )


class Trial(NamedTuple):
    group: tuple
    pairs: list
    orders: list
    ns: tuple


def contrast(v):
    a, b, c, d, e = v
    return Fraction(2 * b, a + e), Fraction(b, d), Fraction(b, c), Fraction(e, a)


def sample(clock, orders, repeats):
    # Decode the two intervals in symmetric positions, then form one ratio per pair.
    pairs, singles, per_solve = [], [], []
    integer_counts = defaultdict(int)
    for j, arm in enumerate(orders):
        position = [arm.index(k) for k in "abcde"]
        first = [clock[10 * j + k] for k in position]
        last = [clock[10 * j + 9 - k] for k in position]
        sums = [x + y for x, y in zip(first, last, strict=True)]
        singles.extend([contrast(first), contrast(last)])
        pairs.append(contrast(sums))
        per_solve.append([Fraction(z, 2 * repeats) for z in sums])

        # Check the two reference contrasts a second way by counting integer inequalities directly in the ten input clocks of this repetition.
        block = clock[10 * j : 10 * j + 10]
        by_arm = defaultdict(int)
        for letter, time in zip(arm + arm[::-1], block, strict=True):
            by_arm[letter] += time
        for i, (x, y) in enumerate(
            ((2 * by_arm["b"], by_arm["a"] + by_arm["e"]), (by_arm["b"], by_arm["d"]))
        ):
            integer_counts[i, "slow"] += 10 * x >= 11 * y
            integer_counts[i, "win"] += 10 * x < 9 * y
    group = tuple(map(median, zip(*pairs)))
    for i in (0, 1):
        require(
            (group[i] >= SLOW) == (integer_counts[i, "slow"] >= 5), "slow threshold"
        )
        require((group[i] < FAST) == (integer_counts[i, "win"] >= 5), "win threshold")
    return Trial(group, pairs, singles, tuple(map(median, zip(*per_solve))))


def fmt(x):
    return f"{float(x):.8f}"


def writer(file, head):
    w = csv.writer(file, delimiter="\t", lineterminator="\n")
    w.writerow(head.split())
    return w.writerow


def collect(root, seeds, blind, put_bad, put_group, details):
    series = defaultdict(list)
    totals = defaultdict(int)
    for host, panel, case, index, seed, repeats, orders, clock, work in read_pair(
        root, seeds, blind, details
    ):
        item = sample(clock, orders, repeats)
        key = host, panel, case
        require(len(series[key]) == index, "group chronology")
        series[key].append(item)
        totals[host] += sum(clock)
        fields = [host, panel, case, index, seed]
        put_group(
            [*fields, *map(fmt, item.group), *map(fmt, item.ns), *(work or [""] * 6)]
        )
        for depth, samples in (
            ("group", [item.group]),
            ("pair", item.pairs),
            ("order", item.orders),
        ):
            for j, ratios in enumerate(samples):
                for metric, x in zip(CONTRASTS, ratios, strict=True):
                    if x >= SLOW:
                        put_bad(
                            [
                                *fields,
                                metric,
                                depth,
                                j,
                                x.numerator,
                                x.denominator,
                                fmt(x),
                            ]
                        )
        if item.group[1] >= SLOW:
            print(
                "Slow B/D group",
                *fields,
                "paired ratios",
                *(fmt(r[1]) for r in item.pairs),
                "E/A",
                fmt(item.group[3]),
                file=details,
            )
    print(
        "Sum of recorded interval seconds",
        {host: ns / 1e9 for host, ns in totals.items()},
    )
    return series


class Interval(NamedTuple):
    lo: Fraction
    estimate: Fraction
    hi: Fraction
    worst_block: Fraction
    slow: int


def intervals(host, panel, case, rows, k, totals, put_cell):
    result = {}
    for i, name in enumerate(CONTRASTS):
        groups = [r.group[i] for r in rows]
        pairs = [x[i] for r in rows for x in r.pairs]
        orders = [x[i] for r in rows for x in r.orders]
        ranked = sorted(groups)
        lo, estimate, hi = ranked[k - 1], median(groups), ranked[-k]
        blocks = [median(groups[j : j + 10]) for j in range(0, len(rows), 10)]
        extras = []
        for depth, (values, width) in enumerate(
            zip((groups, pairs, orders), (1, 9, 18))
        ):
            count = sum(v >= SLOW for v in values)
            value = max(values)
            group, offset = divmod(values.index(value), width)
            location = f"{group}.{offset}"
            extras.extend([count, fmt(value), location])
            entry = totals[name][depth]
            entry[0] += count
            entry[1] += len(values)
            if value > entry[2]:
                entry[2:] = [value, f"{panel}/{case}/{location}"]
        put_cell(
            [
                host,
                panel,
                case,
                name,
                fmt(lo),
                fmt(estimate),
                fmt(hi),
                ",".join(map(fmt, blocks)),
                *extras,
            ]
        )
        result[name] = Interval(lo, estimate, hi, max(blocks), extras[0])
    return result


def miss(cells, n, k):
    return Fraction(2 * cells * sum(math.comb(n, j) for j in range(k)), 2**n)


def sensitivity(series, file):
    # Use one additional rank in each tail of the blind family only.
    main = miss(384, 50, 12)
    blind = miss(64, 40, 10)
    wider = miss(64, 40, 9)
    print(
        "Post hoc sensitivity only, conditional on independent stable groups", file=file
    )
    print("Registered separate bounds", float(main), float(blind), file=file)
    print("Union at unchanged ranks", float(main + blind), file=file)
    print("Blind widening to ranks 9 and 32", float(wider), file=file)
    print(
        "Union with unchanged main and wider blind ranks",
        float(main + wider),
        file=file,
    )
    for host in HOSTS:
        levels = []
        for case in BLIND:
            rows = series[host, "blind", case]
            full, old, _, duplicate = map(sorted, zip(*(r.group for r in rows)))
            for contrast, values in (("B/full", full), ("B/D", old)):
                levels.append((values[31], contrast, case))
            if case in APPLICATIONS or case in ("vent", "lease"):
                print(
                    host,
                    case,
                    "upper B/full and B/D",
                    fmt(full[31]),
                    fmt(old[31]),
                    "E/A interval",
                    fmt(duplicate[8]),
                    fmt(duplicate[31]),
                    file=file,
                )
        upper, contrast, case = max(levels)
        print(host, "maximum upper", contrast, case, fmt(upper), file=file)


def evaluate(series, blind, put_cell, details):
    family = "blind" if blind else "main"
    n, k, tests = (40, 10, 64) if blind else (50, 12, 384)
    require(len(series) * len(CONTRASTS) == tests, "interval count")
    print(family, "simultaneous bound", float(miss(tests, n, k)), "ranks", k, n + 1 - k)
    failures = []
    wins = []
    manual = defaultdict(set)
    for host in HOSTS:
        print(host)
        slow = defaultdict(int)
        gain, duplicate, explicit = [], [], []
        totals = {key: [[0, 0, Fraction(0), ""] for _ in range(3)] for key in CONTRASTS}
        largest = []
        for (machine, panel, case), rows in sorted(series.items()):
            if machine != host:
                continue
            require(len(rows) == n, "group count")
            key = panel + "/" + case
            record = intervals(host, panel, case, rows, k, totals, put_cell)
            eligible = True
            for name in ("B/full", "B/D"):
                item = record[name]
                largest.append((item.hi, key, name))
                if item.hi > SLOW:
                    failures.append((host, key, name, "safety", fmt(item.hi)))
                if item.hi >= FAST or item.worst_block >= 1:
                    eligible = False
                    if not blind and case in PRIMARY:
                        failures.append(
                            (
                                host,
                                key,
                                name,
                                "benefit",
                                fmt(item.hi),
                                fmt(item.worst_block),
                            )
                        )
            slow[case] += record["B/D"].slow
            repeat = record["E/A"]
            if not repeat.lo <= 1 <= repeat.hi:
                duplicate.append((key, fmt(repeat.lo), fmt(repeat.hi)))
                if blind:
                    eligible = False
            control = record["B/C"]
            if control.lo > 1:
                explicit.append(
                    (key, fmt(control.estimate), fmt(control.lo), fmt(control.hi))
                )
                manual[host, panel].add(case)
            if eligible:
                gain.append(case)
            if case in PRIMARY or blind:
                print(
                    key,
                    " ".join(
                        f"{name} {fmt(x.estimate)} [{fmt(x.lo)},{fmt(x.hi)}] worst block {fmt(x.worst_block)} slow {x.slow}"
                        for name, x in record.items()
                    ),
                )
        print(
            "Largest upper endpoints",
            [(fmt(v), key, m) for v, key, m in sorted(largest, reverse=True)[:6]],
        )
        print("B/D slow groups by case", {name: v for name, v in slow.items() if v})
        for metric, levels in totals.items():
            print(
                metric,
                "group / pair / order",
                [(c, size, fmt(v), where) for c, size, v, where in levels],
            )
        print("E/A excludes one", duplicate)
        print("B/C lower above one", explicit)
        print("Both benefits", gain if blind else "see cells.tsv")
        gates = (
            [(BLIND[:5], 10), (BLIND[:6], 12), (BLIND, 16)] if blind else [(CASES, 120)]
        )
        for universe, cap in gates:
            count = sum(slow[case] for case in universe)
            print("B/D slow groups", count, "of", cap * 20, "require <", cap)
            if count >= cap:
                failures.append((host, "all", "B/D", "slow", count, cap))
        wins.append(set(gain))
    panels = ("blind",) if blind else ("a", "b")
    common_manual = set.intersection(*(manual[h, p] for h in HOSTS for p in panels))
    print(
        family,
        "B/C strict lower above one on both hosts and every panel",
        sorted(common_manual),
        file=details,
    )
    if blind:
        common = set.intersection(*wins)
        print("Blind common applications", sorted(common & APPLICATIONS))
        for case in ("vent", "lease"):
            print(case, "qualifies on both hosts", case in common)
        if not common & APPLICATIONS:
            failures.append(("both", "retained", "benefit"))
    print(family, "failures", failures, "decision", "FAIL" if failures else "PASS")
    return not failures


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:

        def output(name):
            return stack.enter_context(
                (out / name).open("x", encoding="utf-8", newline="")
            )

        stack.enter_context(redirect_stdout(output("summary.txt")))
        details = output("details.txt")
        put_cell = writer(
            output("cells.tsv"),
            "host panel case contrast low median high blocks group_count group_max group_pos "
            "pair_count pair_max pair_pos order_count order_max order_pos",
        )
        put_bad = writer(
            output("slow.tsv"),
            "host panel case group seed contrast depth offset numerator denominator ratio",
        )
        put_group = writer(
            output("groups.tsv"),
            "host panel case group seed B/full B/D B/C E/A A_ns B_ns C_ns D_ns E_ns "
            "scores dense_scores terms dense_terms inspect reads",
        )
        seeds = schedules(root)
        decisions = []
        for blind in (False, True):
            series = collect(root, seeds, blind, put_bad, put_group, details)
            decisions.append(evaluate(series, blind, put_cell, details))
            if blind:
                sensitivity(series, output("sensitivity.txt"))
        return all(decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", metavar="RECORDS_DIR", type=Path)
    parser.add_argument("output", metavar="NEW_OUTPUT_DIR", type=Path)
    args = parser.parse_args()
    if not args.records.is_dir():
        parser.error("RECORDS_DIR must contain the recorded trial")
    if args.output.exists():
        parser.error("NEW_OUTPUT_DIR must be a new directory")
    if not run(args.records, args.output):
        raise SystemExit("Statistical gates failed. See summary.txt for details.")
    print("Main and blind statistical gates passed.")


if __name__ == "__main__":
    main()
