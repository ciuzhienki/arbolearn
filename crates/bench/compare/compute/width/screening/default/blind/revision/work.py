"""Predict omitted actions on the six frozen models without using timings."""

import argparse
import math
import sys
from statistics import median

from review import FAMILIES, GENERATORS, counts, original, require, schedule

fma = getattr(math, "fma", original.fma)


def up(x):
    return math.nextafter(x, math.inf)


def score(law, values, gamma):
    # Stored masses add to one exactly. Unequal returns in each of these models always have a common sign, so no cancellation recovery is needed.
    total = 0.0
    low, high = math.inf, -math.inf
    for child, p, r, d in law:
        q = fma(d * gamma, values[child], r) if d else r
        low, high = min(low, q), max(high, q)
        total += p * q
    require(low >= 0 or high <= 0, "check cancellation")
    return low if low == high else total


def predict(name, seed, explicit=False):
    rows, (end, residual, answer, actions) = GENERATORS[name](seed)
    legal = [[(a, law) for a, law in enumerate(row) if law] for row in rows]
    n = len(rows)
    d, m, length = counts(rows)
    warmup = 9 if explicit else 10
    target = 0 if explicit else 2 * n + length + 2 * d
    rivals = sum(max(len(row) - 1, 0) for row in legal)
    laws = [law for row in legal for _, law in row]
    edges = sum(map(len, laws))
    require(all(sum(x[1] for x in law) == 1 for law in laws), "law mass")
    payload = n * len(rows[0]) * 24 + (d + m) * 8 + edges * 32
    require(8 * 48 * n <= payload and rivals > 2 * n and len(rows[0]) > 3, "setup")
    if not explicit and m <= n:
        require(name == "margin", "unexpected bypass")
        return target, [], 0, False, 0, 0

    floor = 0.0 if any(d != 1 for law in laws for _, _, _, d in law) else -math.inf
    rewards = [max((abs(x[2]) for _, law in row for x in law), default=0) for row in legal]
    margin = 32 * max(map(len, laws)) * 2**-52
    gamma = 0.875 if name == "radio" else 1.0
    tolerance = {"radio": 2**-26, "route": 2**-28, "locate": 2**-27}.get(name, 0.0)

    # Independently score the full row on every check. Verify all purported omissions against the full scores and propagate only retained information.
    values = [0.0] * n
    bounds = [(0, len(row), math.inf) for row in legal]
    active = False
    skipped = []
    omitted_edges = 0
    updates = zero_upper = 0
    for t in range(end + 1):
        saved = 0
        after, winners = [], []
        for i, row in enumerate(legal):
            if not row:
                after.append(0.0)
                winners.append(None)
                continue
            scores = [score(law, values, gamma) for _, law in row]
            best = max(scores)
            first = scores.index(best)
            after.append(best)
            winners.append(row[first][0])
            if not active:
                continue

            lo, hi, ceiling = bounds[i]
            seen = scores[lo:hi]
            if max(seen) > ceiling:
                require(max(scores[:lo] + scores[hi:]) <= ceiling, "unsound bound")
                saved += len(row) - len(seen)
                omitted_edges += sum(len(law) for _, law in row[:lo] + row[hi:])
                second = ceiling
            else:
                seen = scores
                second = -math.inf
            for value in seen:
                if value < best:
                    second = max(second, value)
            stop = len(row) - scores[::-1].index(best)
            if stop - first == len(row):
                second = math.inf
            bounds[i] = first, stop, second

        delta = [x - y for x, y in zip(after, values, strict=True)]
        error = max(map(abs, delta))
        if active and t > warmup:
            skipped.append(saved)
        if t == end:
            require(original.bits(error) == original.bits(residual), "residual")
            require(list(map(original.bits, values)) == list(map(original.bits, answer)), "values")
            require(winners == actions, "policy")
            break
        require(error > tolerance, "early convergence")
        if t + 1 == warmup:
            require(error * gamma > tolerance, "warmup")
            active = True
            radius = max(map(abs, after))
        elif active and len(skipped) >= 2 and sum(skipped[-2:]) < target:
            active = False
        elif active:
            radius = max(radius, max(map(abs, after)))
            high = max(max(delta), floor)
            require(not length or high == floor, "local intervals need a separate scan")
            for i, (lo, hi, ceiling) in enumerate(bounds):
                if math.isfinite(ceiling):
                    slack = up(margin * max(radius, rewards[i]))
                    change = up(fma(gamma, up(high), slack))
                    updates += 1
                    if high == 0:
                        zero_upper += 1
                        require(slack >= 4 * sys.float_info.min, "tiny slack")
                        require(change == up(slack), "zero increment")
                    bounds[i] = lo, hi, up(ceiling + change)
        values = after
    require(len(skipped) >= 2, "missing opportunities")
    if name == "three" and not explicit:
        require(skipped == [48, 48] and not active, "three must exit")
    if name == "edge":
        require(skipped == [96] * (128 - warmup) and active, "edge must stay")
    return target, skipped, omitted_edges, active, updates, zero_upper


def spread(items):
    return min(items), median(items), max(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explicit", action="store_true")
    explicit = parser.parse_args().explicit
    for name in FAMILIES:
        data = [predict(name, seed, explicit) for _, seed in schedule()]
        target = data[0][0]
        require(all(row[0] == target for row in data), "threshold variation")
        print(name, "threshold", target, "screened through final check", sum(row[3] for row in data))
        print("  first pair survives", sum(bool(row[1]) and sum(row[1][:2]) >= target for row in data))
        for label, series in (
            ("first pair", [sum(row[1][:2]) for row in data]),
            ("opportunities", [len(row[1]) for row in data]),
            ("omitted actions", [sum(row[1]) for row in data]),
            ("omitted outcomes", [row[2] for row in data]),
            ("bound updates", [row[4] for row in data]),
            ("zero increment updates", [row[5] for row in data]),
        ):
            print(" ", label, "min median max", *spread(series))


if __name__ == "__main__":
    main()
