"""Generate the frozen order and check complete independent screening trials."""

import argparse
import hashlib
import itertools
import math
import statistics
import struct
from fractions import Fraction as F
from pathlib import Path

DRAW = bytes.fromhex(
    "308072b53a2818c0e8ef94c0e8a594af4d1a6271e6135d2e2f387708840bee05"
)
MASK = 2**64 - 1
FAMILIES = ("radio", "route", "margin")
ORDERS = ("ABECD", "BCADE", "CDBEA", "DECAB", "EADBC")
GROUPS = 40
LIMIT = F(11, 10)
WIN = F(9, 10)


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def schedule():
    seen = set()
    for i in range(GROUPS):
        digest = hashlib.sha256(DRAW + f"blind/{i}".encode("ascii")).digest()
        seed = int.from_bytes(digest[:8], "little")
        require(seed not in seen, "duplicate group seed")
        seen.add(seed)
        yield i, seed


def words(seed):
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        x = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
        yield x ^ (x >> 31)


def bits(x):
    return struct.pack(">d", x).hex()


def metadata(rows):
    """Count the payload and check every raw outcome, including signed zeros."""
    digest = 0xCBF29CE484222325
    legal = outcomes = 0
    for row in rows:
        require(len(row) == len(rows[0]), "inconsistent width")
        for law in row:
            legal += bool(law)
            outcomes += len(law)
            digest = ((digest ^ len(law)) * 0x100000001B3) & MASK
            for j, p, r, d in law:
                for word in (j, int(bits(p), 16), int(bits(r), 16), int(bits(d), 16)):
                    digest = ((digest ^ word) * 0x100000001B3) & MASK
    return len(rows), len(rows[0]), legal, outcomes, f"{digest:016x}"


def linear(rows):
    """Solve an augmented system over the rationals."""
    for i, row in enumerate(rows):
        pivot = row[i]
        require(pivot != 0, "singular channel system")
        rows[i] = [x / pivot for x in row]
        for j, other in enumerate(rows):
            if j != i:
                rows[j] = [
                    x - other[i] * y for x, y in zip(other, rows[i], strict=True)
                ]
    return [v[-1] for v in rows]


def iterate(count, step, tolerance):
    values = [0.0] * count
    for sweeps in range(193):
        after, actions = step(values)
        residual = max(abs(x - y) for x, y in zip(values, after, strict=True))
        if residual <= tolerance:
            return sweeps, residual, values, actions
        values = after
    raise ValueError("application did not converge by the registered limit")


def fma(g, x, y):
    if hasattr(math, "fma"):
        return math.fma(g, x, y)
    return float(F(g) * F(x) + F(y))


def radio(seed):
    random = words(seed)
    k = next(random) % 3 + 1
    fee = F(next(random) % 4 + 1, 32)
    matrix = []
    rows = []
    for g in range(8):
        down, up = (F(next(random) % 3 + 1, 8) for _ in range(2))
        changes = (
            (max(g - 1, 0), down),
            (g, 1 - down - up),
            (min(g + 1, 7), up),
        )
        # With optimal mode g, the next mode differs precisely on a grade change.
        eq = [F(int(g == h)) for h in range(8)]
        matching = g + 1 - F(k * (g + 1) ** 2, 256)
        for h, p in changes:
            eq[h] -= F(7, 8) * p
            if g != h:
                matching -= F(7, 8) * p * fee
        matrix.append([*eq, matching])
        for previous in range(8):
            row = []
            for mode in range(8):
                rate = mode + 1
                r = F(rate, 1 if mode <= g else 16) - F(k * rate**2, 256)
                if previous != mode:
                    r -= fee
                row.append([(8 * h + mode, float(p), float(r), 1) for h, p in changes])
            rows.append(row)

    def step(values):
        # Only a matching and a switching return per grade are distinct.
        # The gap in the protocol proves the maximizing mode at each horizon.
        after = []
        for g in range(8):
            pair = []
            for prev in (g, (g + 1) % 8):
                joint = 0.0
                terms = []
                for j, p, reward, _ in rows[8 * g + prev][g]:
                    q = fma(0.875, values[j], reward)
                    terms.append(q)
                    joint += p * q
                pair.append(terms[0] if min(terms) == max(terms) else joint)
            after.extend(pair[int(prev != g)] for prev in range(8))
        return after, [i // 8 for i in range(64)]

    z = linear(matrix)
    result = iterate(64, step, 2**-26)
    for i, value in enumerate(result[2]):
        g, p = divmod(i, 8)
        exact = z[g] - (fee if g != p else 0)
        require(abs(F(value) - exact) <= F(1, 2**20), "radio value")
    return rows, result


def route(seed):
    random = words(seed)
    rows = []
    units = {}
    for stop in range(49):
        row = []
        for distance in range(1, 9):
            end = stop + distance
            if end > 48:
                row.append([])
                continue
            word = next(random)
            ticks = 16 + 4 * distance + distance**2 + (word & 15)
            hold = 0.5 if word & 16 else 0.25
            units[stop, end] = ticks * (3 if hold == 0.5 else 2)
            r = -ticks / 64
            row.append([(stop, hold, r, 1), (end, 1 - hold, r, 1)])
        rows.append(row)

    def step(values):
        after = []
        actions = []
        for row in rows[:-1]:
            scores = []
            for law in row:
                if not law:
                    continue
                (i, p, r, _), (j, q, _, _) = law
                left, right = r + values[i], r + values[j]
                scores.append(left if left == right else p * left + q * right)
            best = max(scores)
            after.append(best)
            actions.append(scores.index(best))
        return [*after, 0.0], [*actions, None]

    result = iterate(49, step, 2**-28)
    values, actions = result[2:]
    require(bits(values[-1]) == bits(0.0) and actions[-1] is None, "route terminal")
    exact = [0] * 49
    for i in reversed(range(48)):
        alternatives = [
            units[i, j] + exact[j] for j in range(i + 1, min(i + 8, 48) + 1)
        ]
        exact[i] = min(alternatives)
        require(alternatives[actions[i]] == exact[i], "route policy")
        require(abs(F(values[i]) + F(exact[i], 96)) <= F(1, 2**20), "route value")
    return rows, result


def margin(seed):
    rng = words(seed)
    offset, parity = next(rng) % 91, next(rng) % 2
    rows = []
    for i in range(96):
        gap = (next(rng) % 7 + 1) / 8
        cost = next(rng) % 256 + 256
        last = next(rng) % 1024 + 1024
        middle = -1 - gap if (i + parity) % 2 else -cost
        wages = [-1, middle, middle, middle, -1, -last]
        start = (i + offset) % 91
        rows.append([[(start + j, 1, r, int(j != 5))] for j, r in enumerate(wages)])
    return rows, (128, 1.0, [-128.0] * 96, [0] * 96)


def expected():
    generators = dict(radio=radio, route=route, margin=margin)
    permutations = tuple(itertools.permutations(FAMILIES))
    for group, seed in schedule():
        for name in permutations[seed % 6]:
            rows, (n, residual, values, actions) = generators[name](seed)
            yield [
                str(group),
                str(seed),
                name,
                ORDERS[group % 5],
                *map(str, metadata(rows)),
                str(n),
                bits(residual),
                ",".join(map(bits, values)),
                ",".join("-" if x is None else str(x) for x in actions),
            ]


def check_lines(lines, records, label, detail):
    require(len(lines) == len(records), f"{label} incomplete or extra rows")
    result = {k: [] for k in FAMILIES}
    for line, record in zip(lines, records, strict=True):
        fields = line.split("\t")
        group, _, family, order = record[:4]
        case = f"{label} group {group} {family}"
        require(len(fields) == 23, f"{case} column count")
        for i, x in enumerate(record):
            require(fields[i] == x, f"{case} deterministic column {i}")
        clocks = fields[13:]
        require(all(z.isascii() and z.isdecimal() and int(z) > 0 for z in clocks), case)
        totals = dict.fromkeys("ABCDE", 0)
        for arm, ns in zip(order + order[::-1], clocks, strict=True):
            totals[arm] += int(ns)
        a, b, c, d, e = (totals[k] for k in "ABCDE")
        ratios = {
            "auto/dense": F(2 * b, a + e),
            "auto/prior": F(b, d),
            "auto/explicit": F(b, c),
            "duplicate": F(e, a),
        }
        result[family].append((ratios, totals))
        if detail:
            print(case, "A B C D E ns", *totals.values(), "ratios", *map(float, ratios.values()))
    return result


def summarize(records, label):
    print(label)
    total_slow = 0
    safe = True
    wins = set()
    for name, rows in records.items():
        require(len(rows) == GROUPS, f"{name} missing observations")
        benefit = name != "margin"
        print(
            name,
            "median us per solve, A B C D E",
            *(round(statistics.median(t[k] for _, t in rows) / 2000, 3) for k in "ABCDE"),
        )
        for key in rows[0][0]:
            sequence = [r[key] for r, _ in rows]
            ordered = sorted(sequence)
            lo, hi = ordered[9], ordered[30]
            med = statistics.median(sequence)
            blocks = [statistics.median(sequence[i : i + 10]) for i in range(0, 40, 10)]
            slow = sum(r >= LIMIT for r in sequence)
            print(
                " ",
                key,
                f"{float(med):.6f} [{float(lo):.6f}, {float(hi):.6f}]",
                "worst",
                f"{float(max(sequence)):.6f}",
                "at least 1.10",
                slow,
                "blocks",
                *(f"{float(r):.6f}" for r in blocks),
            )
            if key == "auto/prior":
                total_slow += slow
            if key in ("auto/dense", "auto/prior"):
                safe &= hi <= LIMIT
                benefit &= hi < WIN and max(blocks) < 1
            if key == "duplicate" and not lo <= 1 <= hi:
                print("  duplicate interval excludes one")
                benefit = False
        if benefit:
            wins.add(name)
    safe &= total_slow < 6
    print("auto/prior at least 1.10", total_slow, "of 120")
    print("safety gate", safe, "qualifying applications", sorted(wins))
    return safe, wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("schedule")
    commands.add_parser("self-check")
    check = commands.add_parser("check")
    check.add_argument("arm", type=Path)
    check.add_argument("x86", type=Path)
    check.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.mode == "schedule":
        for i, seed in schedule():
            print(i, seed, sep="\t")
        return
    records = list(expected())
    require(len(records) == 120, "case count")
    for family in FAMILIES:
        subset = [r for r in records if r[2] == family]
        require(len(subset) == 40, "family count")
        require(len({r[8] for r in subset}) == 40, "duplicate model")
        _, _, _, _, states, width, legal, edges = subset[0][:8]
        payload = 24 * int(states) * int(width) + 8 * int(legal) + 32 * int(edges)
        cache = 48 * int(states)
        require(8 * cache <= payload, "model payload")
        print(family, "model bytes", payload, "cache bytes", cache)
    error = F(24 * 2 * sum(math.comb(GROUPS, k) for k in range(10)), 2**GROUPS)
    print("family error bound", float(error))
    if args.mode == "self-check":
        return
    require(not args.arm.samefile(args.x86), "expected separate hosts")
    print("Checked against the independently generated rows")
    decisions = []
    for path, host in [(args.arm, "HW1"), (args.x86, "HW4")]:
        lines = path.read_text(encoding="ascii").splitlines()
        decisions.append(summarize(check_lines(lines, records, host, args.detail), host))
    common = decisions[0][1] & decisions[1][1]
    passes = all(safe for safe, _ in decisions) and bool(common)
    print("common applications", sorted(common))
    print("blind decision", "pass" if passes else "retain explicit screening")


if __name__ == "__main__":
    main()
