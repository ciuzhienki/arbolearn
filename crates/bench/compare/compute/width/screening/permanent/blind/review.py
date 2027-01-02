"""Rebuild all eight models and compare the two independent timing panels."""

import argparse
import hashlib
import importlib.util
import itertools
import math
from fractions import Fraction as F
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "default" / "blind" / "revision"
SPEC = importlib.util.spec_from_file_location("revision", PREVIOUS / "review.py")
revision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(revision)
original = revision.original
require = revision.require
fma = getattr(math, "fma", original.fma)
G = F(15, 16)
DIGEST = "d859bce51637b67d3dc855a659485f02ed403ee8263b937d19b3e139be1f4541"
RETAINED = revision.FAMILIES
ADDED = ("vent", "lease")
FAMILIES = RETAINED + ADDED
# Extend the earlier reader's output dictionary without changing its clock checks.
revision.FAMILIES = FAMILIES
APPLICATIONS = {"radio", "route", "locate"}


def schedule(path):
    opening = bytes.fromhex(path.read_text(encoding="ascii").strip())
    require(len(opening) == 32 and hashlib.sha256(opening).hexdigest() == DIGEST, "opening")
    seen = {seed for _, seed in itertools.chain(original.schedule(), revision.schedule())}
    for i in range(40):
        digest = hashlib.sha256(opening + f"permanent/{i}".encode("ascii")).digest()
        seed = int.from_bytes(digest[:8], "little")
        require(seed not in seen, "repeated group")
        seen.add(seed)
        yield i, seed


def score(law, values):
    # Both new tasks keep every nonconstant law away from cancellation.
    # Use the exact return shortcut and the ordered binary64 dot product.
    total = 0.0
    lo, hi = math.inf, -math.inf
    for j, p, reward, _ in law:
        q = fma(0.9375, values[j], reward)
        lo, hi = min(lo, q), max(hi, q)
        total += p * q
    require(lo >= 0 or hi <= 0, "mixed signs need a cancellation check")
    return lo if lo == hi else total


def replay(rows, limit, tolerance, rotations=None):
    legal = [[(a, law) for a, law in enumerate(row) if law] for row in rows]
    values = [0.0] * len(rows)
    for t in range(limit + 1):
        after, actions = [], []
        for row in legal:
            scores = [score(law, values) for a, law in row]
            best = max(scores)
            actions.append(row[scores.index(best)][0])
            after.append(best)
        if rotations is not None:
            for i, r in enumerate(rotations):
                require(actions[i + 1] == (5 * (t % 2) - r) % 6, "lease reversal")
        delta = [x - y for x, y in zip(after, values, strict=True)]
        if t == 10:
            increments = delta
        residual = max(map(abs, delta))
        if t == limit or residual <= tolerance:
            require(t > 10, "missing anchor")
            return (t, residual, values, actions), increments
        values = after
    raise AssertionError("horizon check")


def vent(seed):
    rng = original.words(seed)
    rows = []
    for h, (base, extra) in enumerate(zip([24, 144, 88, 40], [0, 3, 1, 0], strict=True)):
        gain = extra + next(rng) % 2
        price = 3 + next(rng) % 8
        left, right = (1 + next(rng) % 3 for _ in range(2))
        for j in range(8):
            row = []
            for a in range(6):
                law = []
                for shock, ticks in enumerate((left, 8 - left - right, right), -1):
                    k = min(7, max(0, j + shock + gain - a))
                    cost = base + price * a + 4 * (k - 3) ** 2
                    law.append(((8 * h + 8 + k) % 32, ticks / 8, -cost / 32, 1))
                row.append(law)
            rows.append(row)
    result, delta = replay(rows, 448, 2**-30)
    _, residual, values, actions = result
    require(residual <= 2**-30, "vent convergence")
    matrix = []
    for i, a in enumerate(actions):
        equation = [F(i == j) for j in range(32)] + [F(0)]
        for child, p, reward, _ in rows[i][a]:
            equation[child] -= G * F(p)
            equation[-1] += F(p) * F(reward)
        matrix.append(equation)
    exact = original.linear(matrix)
    improvement = max(
        sum(F(p) * (F(r) + G * exact[j]) for j, p, r, _ in law) - exact[i]
        for i, row in enumerate(rows)
        for law in row
    )
    error = max(abs(F(x) - y) for x, y in zip(values, exact, strict=True))
    bound = error + 16 * improvement
    require(improvement >= 0 and bound <= F(1, 2**22), "vent policy or value")

    def span(xs):
        return max(xs) - min(xs)

    within = max(span(delta[i : i + 8]) for i in range(0, 32, 8))
    return rows, result, (span(delta), within, improvement, bound)


def streams(t, sectors, fees):
    """The whole value vector at a finite payment horizon, over the rationals."""
    def phases(n):
        for b, x in sectors:
            common = b * (1 - G**n) / (1 - G)
            unit = (1 + G) * x / (1 - G**2)
            yield common + unit * (1 - G ** (2 * ((n + 1) // 2)))
            yield common + G * unit * (1 - G ** (2 * (n // 2)))

    def brokers(n):
        pay = list(phases(n - 1))
        p = F(1 if n % 2 else 6, 8)
        for i, f in enumerate(fees):
            h = 2 * (i % 4)
            premium = p * sectors[i % 4][1]
            yield -f + G * (p * pay[h] + (1 - p) * pay[h + 1] - premium)

    start = -F(1, 8) + G * sum(brokers(t - 1)) / 32
    return [start, *brokers(t), *phases(t)]


def lease(seed):
    rng = original.words(seed)
    sectors = [(F(24 + next(rng) % 8, 8), F(8 + next(rng) % 8, 8)) for _ in range(4)]
    offers = [(F(1 + next(rng) % 16, 64), next(rng) % 6) for _ in range(32)]
    fees, rotations = zip(*offers)

    def forced(law):
        return [law, [], [], [], [], []]

    rows = [forced([(i, 1 / 32, -1 / 8, 1) for i in range(1, 33)])]
    for i, (fee, rotation) in enumerate(offers):
        high = 33 + 2 * (i % 4)
        row = []
        for a in range(6):
            p = F(1 + (a + rotation) % 6, 8)
            r = -float(fee + G * p * sectors[i % 4][1])
            row.append([(high, float(p), r, 1), (high + 1, float(1 - p), r, 1)])
        rows.append(row)
    for g, (b, x) in enumerate(sectors):
        rows.append(forced([(34 + 2 * g, 1, float(b + (1 + G) * x), 1)]))
        rows.append(forced([(33 + 2 * g, 1, float(b), 1)]))
    horizon = 127 + seed % 2
    result, _ = replay(rows, horizon, 0, rotations)
    n, residual, values, _ = result
    require(n == horizon and residual > 0, "lease horizon")
    exact = streams(n, sectors, fees)
    after = streams(n + 1, sectors, fees)
    error = max(abs(F(x) - y) for x, y in zip(values, exact, strict=True))
    difference = max(abs(x - y) for x, y in zip(after, exact, strict=True))
    residual_error = abs(F(residual) - difference)
    require(max(error, residual_error) <= F(1, 2**34), "lease finite stream")
    return rows, result, (32 * n, error, residual_error)


def expected(groups, detail):
    permutations = tuple(itertools.permutations(FAMILIES))
    records = []
    evidence = {k: [] for k in ADDED}
    fresh = dict(vent=vent, lease=lease)
    for group, seed in groups:
        order = "".join(original.ORDERS[(group + j) % 5] for j in range(9))
        for name in permutations[seed % len(permutations)]:
            if name in ADDED:
                rows, answer, checks = fresh[name](seed)
                evidence[name].append(checks)
                if detail:
                    print(name, group, "numerical checks", *checks)
            else:
                rows, answer = revision.GENERATORS[name](seed)
            n, residual, values, actions = answer
            fields = [
                str(group), str(seed), name, order, *map(str, original.metadata(rows)),
                str(n), original.bits(residual), ",".join(map(original.bits, values)),
                ",".join("-" if a is None else str(a) for a in actions),
            ]
            records.append((fields, None))
    require(len(records) == 320, "case count")
    for family in FAMILIES:
        subset = [row for row, _ in records if row[2] == family]
        require(len(subset) == len({r[8] for r in subset}) == 40, "model count")
        n, width, legal, edges = map(int, subset[0][4:8])
        payload = n * width * 24 + legal * 8 + edges * 32
        print(family, "model bytes", payload, "sweeps", median(int(row[9]) for row in subset))
    labels = {
        "vent": ["global span", "within shifts", "policy improvement", "error bound"],
        "lease": ["reversals", "value error", "residual error"],
    }
    for name in ADDED:
        for label, series in zip(labels[name], zip(*evidence[name]), strict=True):
            print(name, label, "min median max", *map(float, (min(series), median(series), max(series))))
    require({r[0] for r in evidence["lease"]} == {32 * 127, 32 * 128}, "both parities")
    intervals = 2 * len(FAMILIES) * len(revision.CONTRASTS)
    miss = intervals * 2 * sum(math.comb(40, k) for k in range(10)) / 2**40
    require(intervals == 64 and miss < 0.043492, "simultaneous coverage")
    print("family error bound", miss)
    return records


def summarize(records, host):
    safe, wins = True, set()
    slow = {}
    all_pairs, all_orders = [], []
    print(host)
    for name, rows in records.items():
        require(len(rows) == 40, "group count")
        qualifies = name in APPLICATIONS or name in ADDED
        print(
            name,
            "median us per solve A B C D E",
            *(round(median(r[3][i] for r in rows) / 2000, 3) for i in range(5)),
        )
        for i, contrast in enumerate(revision.CONTRASTS):
            groups = [r[0][i] for r in rows]
            pairs = [x[i] for r in rows for x in r[1]]
            orders = [x[i] for r in rows for x in r[2]]
            ordered = sorted(groups)
            lo, hi = ordered[9], ordered[30]
            blocks = [median(groups[j : j + 10]) for j in range(0, 40, 10)]
            print(
                " ", contrast, "median lo hi", revision.render([median(groups), lo, hi]),
                "blocks", revision.render(blocks),
                "slow, total, worst by group", *revision.extremes(groups),
                "by pair", *revision.extremes(pairs), "by order", *revision.extremes(orders),
            )
            if contrast == "auto/prior":
                slow[name] = sum(x >= revision.LIMIT for x in groups)
                all_pairs.extend(pairs)
                all_orders.extend(orders)
            if contrast in ("auto/prior", "auto/dense"):
                safe &= hi <= revision.LIMIT
                qualifies &= hi < revision.WIN and max(blocks) < 1
            if contrast == "duplicate" and not lo <= 1 <= hi:
                print("  duplicate interval excludes one")
                qualifies = False
        if qualifies:
            wins.add(name)
    for families in (revision.PRIMARY, RETAINED, FAMILIES):
        count = sum(slow[name] for name in families)
        total = 40 * len(families)
        safe &= count * 20 < total
        print("auto/prior slow groups", count, "of", total)
    print("auto/prior slow, total, worst by pair", *revision.extremes(all_pairs),
          "by order", *revision.extremes(all_orders))
    print("safety gate", safe, "qualifying applications", sorted(wins))
    return safe, wins


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    for mode in ("schedule", "self-check", "check"):
        command = commands.add_parser(mode)
        command.add_argument("--opening", type=Path, default=HERE / "opening.hex")
        if mode != "schedule":
            command.add_argument("--detail", action="store_true")
        if mode == "check":
            command.add_argument("arm", type=Path)
            command.add_argument("x86", type=Path)
    args = cli.parse_args()
    groups = list(schedule(args.opening))
    if args.mode == "schedule":
        for i, seed in groups:
            print(i, seed, sep="\t")
        return
    records = expected(groups, args.detail)
    if args.mode == "self-check":
        return
    require(not args.arm.samefile(args.x86), "expected two hosts")
    decisions = []
    for path, host in [(args.arm, "HW1"), (args.x86, "HW4")]:
        lines = path.read_text(encoding="ascii").splitlines()
        data = revision.check_lines(lines, records, host, args.detail)
        decisions.append(summarize(data, host))
    common = decisions[0][1] & decisions[1][1]
    passes = all(safe for safe, _ in decisions) and bool(common & APPLICATIONS)
    print("common retained applications", sorted(common & APPLICATIONS))
    for name in ADDED:
        print(name, "qualifies on both hosts", name in common)
    print("blind decision", "pass" if passes else "keep permanent screening out of the default")


if __name__ == "__main__":
    main()
