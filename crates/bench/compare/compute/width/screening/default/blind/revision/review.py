"""Check all model bits and tabulate every order in the second blind challenge."""

import argparse
import hashlib
import importlib.util
import itertools
import math
from fractions import Fraction as F
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("original", HERE.parent / "review.py")
original = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(original)
require = original.require
DRAW = bytes.fromhex(
    "506f345682cdf1b9c7ca08b981d5d3cbe79699855cff2d15b2b8427d616ce9f7"
)
PRIMARY = (*original.FAMILIES, "locate", "three")
FAMILIES = (*PRIMARY, "edge")
PAIRS = 9
GROUPS = 40
LIMIT = F(11, 10)
WIN = F(9, 10)
CONTRASTS = ("auto/dense", "auto/prior", "auto/explicit", "duplicate")


def schedule():
    seen = {seed for _, seed in original.schedule()}
    for i in range(GROUPS):
        digest = hashlib.sha256(DRAW + f"revision/{i}".encode("ascii")).digest()
        seed = int.from_bytes(digest[:8], "little")
        require(seed not in seen, "duplicate group seed")
        seen.add(seed)
        yield i, seed


def locate(seed):
    rng = original.words(seed)
    cells = list(itertools.combinations(range(17), 2))
    ids = {cell: i for i, cell in enumerate(cells)}
    require(ids[0, 16] == 15, "incorrect start")
    rows = []
    costs = {}
    for i, j in cells:
        row = [[] for _ in range(15)]
        for k in range(i + 1, j):
            costs[i, j, k] = ticks = 8 + next(rng) % 16
            counts = [(i, j, 16 - j + i), (i, k, k - i), (k, j, j - k)]
            row[k - 1] = [
                (ids[l, h], n / 16, -ticks / 16, 1) for l, h, n in counts if n
            ]
        rows.append(row)

    exact = {}
    for i, j in sorted(cells, key=lambda x: x[1] - x[0]):
        exact[i, j] = min(
            (
                costs[i, j, k] + exact[i, k] + exact[k, j]
                for k in range(i + 1, j)
            ),
            default=0,
        )

    legal = [[(a, law) for a, law in enumerate(row) if law] for row in rows]
    values = [0.0] * len(rows)
    for t in range(257):
        after, actions = [], []
        for choices in legal:
            leader, top = None, 0.0
            for a, law in choices:
                total = 0.0
                first = None
                equal = True
                for child, p, reward, _ in law:
                    q = reward + values[child]
                    if first is None:
                        first = q
                    equal &= first == q
                    total += p * q
                score = first if equal else total
                if leader is None or score > top:
                    leader, top = a, score
            after.append(top)
            actions.append(leader)
        residual = max(abs(x - y) for x, y in zip(values, after, strict=True))
        if residual <= 2**-27:
            break
        values = after
    else:
        raise ValueError("locate failed to converge")

    for (i, j), a, value in zip(cells, actions, values, strict=True):
        if j - i == 1:
            require(a is None and original.bits(value) == "0" * 16, "locate terminal")
        else:
            k = a + 1
            path = costs[i, j, k] + exact[i, k] + exact[k, j]
            require(path == exact[i, j], "locate suboptimal policy")
        gap = abs(F(value) + F(exact[i, j], j - i))
        require(gap <= F(1, 2**20), "locate value")
    return rows, (t, residual, values, actions)


def three(seed, exact=False):
    rng = original.words(seed)
    parity = next(rng) % 2
    rows = []
    for i in range(96):
        gap = (next(rng) % 7 + 1) / 8
        penalty = next(rng) % 1024 + 1024
        odd = (i + parity) % 2
        row = []
        legal = 4 if i == 1 - parity else 3
        for a in range(legal):
            p = (next(rng) % 7 + 1) / 8
            if exact:
                constant = a == legal - 1
                r = -penalty if constant else -1
            else:
                constant = a >= 2 and not (odd and a == 2)
                r = -penalty if constant else (-1 - gap if a == 2 else -1)
            row.append([(0, p, r, int(not constant)), (95, 1 - p, r, int(not constant))])
        rows.append(row + [[] for _ in range(8 - len(row))])
    return rows, (128, 1.0, [-128.0] * 96, [0] * 96)


GENERATORS = {
    "radio": original.radio,
    "route": original.route,
    "margin": original.margin,
    "locate": locate,
    "three": three,
    "edge": lambda seed: three(seed, exact=True),
}


def counts(rows):
    single = stochastic = length = 0
    previous = None
    for row in rows:
        n = sum(bool(law) for law in row)
        single += sum(len(law) == 1 for law in row)
        stochastic += sum(len(law) > 1 for law in row)
        if n < 2:
            continue
        destinations = [edge[0] for law in row for edge in law]
        current = (min(destinations), max(destinations) + 1)
        span = current[1] - current[0]
        if span <= n and span < len(rows) and current != previous:
            previous = current
            length += span
    return single, stochastic, length


def expected():
    permutations = tuple(itertools.permutations(PRIMARY))
    for group, seed in schedule():
        order = "".join(original.ORDERS[(group + j) % 5] for j in range(PAIRS))
        for name in (*permutations[seed % 120], "edge"):
            rows, (n, residual, values, actions) = GENERATORS[name](seed)
            states, width, legal, edges, fingerprint = original.metadata(rows)
            d, m, length = counts(rows)
            if name in ("three", "edge"):
                require((d, m, length) == (0, 289, 0), "three-action threshold")
            yield [
                str(group),
                str(seed),
                name,
                order,
                str(states),
                str(width),
                str(legal),
                str(edges),
                fingerprint,
                str(n),
                original.bits(residual),
                ",".join(map(original.bits, values)),
                ",".join("-" if x is None else str(x) for x in actions),
            ], (d, m, length)


def ratios(values):
    a, b, c, d, e = (values[k] for k in "ABCDE")
    return F(2 * b, a + e), F(b, d), F(b, c), F(e, a)


def render(values):
    return " ".join(f"{float(x):.7f}" for x in values)


def check_lines(lines, records, host, detail):
    require(len(lines) == len(records), f"{host} incomplete or extra rows")
    result = {name: [] for name in FAMILIES}
    for line, (row, _) in zip(lines, records, strict=True):
        fields = line.split("\t")
        group, _, name, order = row[:4]
        where = f"{host} group {group} {name}"
        require(len(fields) == 13 + PAIRS * 10, f"{where} column count")
        for i, x in enumerate(row):
            require(fields[i] == x, f"{where} deterministic column {i}")
        clocks = fields[13:]
        require(all(z.isascii() and z.isdecimal() and int(z) > 0 for z in clocks), where)
        individual = []
        paired = []
        durations = []
        for j in range(PAIRS):
            forward = order[5 * j : 5 * j + 5]
            clock = list(map(int, clocks[10 * j : 10 * j + 10]))
            left = dict(zip(forward, clock[:5], strict=True))
            right = dict(zip(forward[::-1], clock[5:], strict=True))
            totals = {k: left[k] + right[k] for k in "ABCDE"}
            durations.append(tuple(totals.values()))
            individual.extend((ratios(left), ratios(right)))
            paired.append(ratios(totals))
            if detail:
                print(where, "pair", j, render(paired[-1]), "raw", render(individual[-2]), render(individual[-1]))
        estimates = tuple(map(median, zip(*paired)))
        times = tuple(map(median, zip(*durations)))
        if detail:
            print(where, "group", render(estimates))
        result[name].append((estimates, paired, individual, times))
    return result


def extremes(xs):
    return sum(v >= LIMIT for v in xs), len(xs), f"{float(max(xs)):.7f}"


def summarize(records, host):
    safe, wins = True, set()
    slow = primary_slow = 0
    all_pairs = []
    all_orders = []
    print(host)
    for name, rows in records.items():
        require(len(rows) == GROUPS, "group count")
        qualifies = name in ("radio", "route", "locate")
        print(
            name,
            "median us per solve A B C D E",
            *(round(median(r[3][i] for r in rows) / 2000, 3) for i in range(5)),
        )
        for i, key in enumerate(CONTRASTS):
            sequence = [r[0][i] for r in rows]
            pairs = [x[i] for r in rows for x in r[1]]
            orders = [x[i] for r in rows for x in r[2]]
            ordered = sorted(sequence)
            lo, hi = ordered[9], ordered[30]
            blocks = [median(sequence[j : j + 10]) for j in range(0, 40, 10)]
            print(
                " ", key, "median lo hi", render([median(sequence), lo, hi]),
                "blocks", render(blocks),
                "slow, total, worst by group", *extremes(sequence),
                "by pair", *extremes(pairs), "by order", *extremes(orders),
            )
            if key == "auto/prior":
                events = sum(x >= LIMIT for x in sequence)
                slow += events
                if name in PRIMARY:
                    primary_slow += events
                all_pairs.extend(pairs)
                all_orders.extend(orders)
            if key in ("auto/prior", "auto/dense"):
                safe &= hi <= LIMIT
                qualifies &= hi < WIN and max(blocks) < 1
            if key == "duplicate" and not lo <= 1 <= hi:
                print("  duplicate interval excludes one")
                qualifies = False
        if qualifies:
            wins.add(name)
    safe &= primary_slow < 10 and slow < 12
    print("auto/prior slow groups", primary_slow, "of 200 and", slow, "of 240")
    print("auto/prior slow, total, worst by pair", *extremes(all_pairs), "by order", *extremes(all_orders))
    print("safety gate", safe, "qualifying applications", sorted(wins))
    return safe, wins


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    commands.add_parser("schedule")
    commands.add_parser("self-check")
    check = commands.add_parser("check")
    check.add_argument("arm", type=Path)
    check.add_argument("x86", type=Path)
    check.add_argument("--detail", action="store_true")
    args = cli.parse_args()
    if args.mode == "schedule":
        for i, seed in schedule():
            print(i, seed, sep="\t")
        return
    records = list(expected())
    require(len(records) == 240, "case count")
    for name in FAMILIES:
        subset = [(row, cost) for row, cost in records if row[2] == name]
        require(len(subset) == GROUPS, "family count")
        require(len({row[8] for row, _ in subset}) == GROUPS, "duplicate model")
        row, (d, m, length) = subset[0]
        require(all(cost == subset[0][1] for _, cost in subset), "cost counts changed")
        states, width, legal, edges = map(int, row[4:8])
        payload = states * width * 24 + legal * 8 + edges * 32
        print(name, "model bytes", payload, "cache bytes", states * 48, "D M L", d, m, length)
    intervals = 2 * len(FAMILIES) * len(CONTRASTS)
    miss = intervals * 2 * sum(math.comb(GROUPS, k) for k in range(10)) / 2**GROUPS
    require(intervals == 48 and miss < 0.03262, "simultaneous coverage")
    print("family error bound", miss)
    if args.mode == "self-check":
        return
    require(not args.arm.samefile(args.x86), "expected two hosts")
    decisions = []
    for path, host in [(args.arm, "HW1"), (args.x86, "HW4")]:
        lines = path.read_text(encoding="ascii").splitlines()
        decisions.append(summarize(check_lines(lines, records, host, args.detail), host))
    common = decisions[0][1] & decisions[1][1]
    passes = all(safe for safe, _ in decisions) and bool(common)
    print("common qualifying applications", sorted(common))
    print("unseen location task qualifies", "locate" in common)
    print("blind decision", "pass" if passes else "retain explicit screening")


if __name__ == "__main__":
    main()
