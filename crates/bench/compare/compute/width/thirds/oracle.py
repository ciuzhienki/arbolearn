"""Independent integer expectations and flat schedules, including every observed pull."""

from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, product
from math import ceil

import collect as c
from collect import require

MASK = (1 << 64) - 1
FLAT = ("B3", "ASH", "Cycle")


class Events:
    def __init__(self, key):
        self.key = key

    def uniform(self, size):
        while True:
            self.key = (self.key + 0x9E3779B97F4A7C15) & MASK
            z = self.key
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
            z ^= z >> 31
            if z >= (1 << 64) % size:
                return z % size

    def permute(self, values):
        result = list(values)
        for k in range(len(result), 1, -1):
            j = self.uniform(k)
            result[k - 1], result[j] = result[j], result[k - 1]
        return result


def stock(rng):
    start = rng.uniform(24)
    masses = [1024 + 5 * (2 * rng.uniform(1024) + 1) for _ in range(3)]
    cuts = list(accumulate(masses))
    scale = (2300 + 1311) * 19

    def value(a, i, j):
        stock = start
        result = 0
        for order, price, event in zip(divmod(a, 24), (10, 9), (i, j), strict=True):
            stock = min(stock + order, 23)
            sold = min(stock, (4, 11, 20)[event])
            stock -= sold
            result += price * (100 * sold - 45 * order - 12 * stock)
        return result + 19 * 1311

    def expected(a):
        return sum(
            masses[i] * masses[j] * value(a, i, j)
            for i, j in product(range(3), repeat=2)
        )

    def sample(a, r):
        return value(a, *(bisect_right(cuts, r.uniform(cuts[-1])) for _ in range(2)))

    return scale, scale * cuts[-1] ** 2, expected, sample


def dispatch(rng):
    offers = [(4 + rng.uniform(9), 2 + rng.uniform(9)) for _ in range(48 + 144)]

    def future(a, miss):
        depot, command = divmod(a, 3)
        return offers[48 + 3 * ((depot + miss) % 48) + command]

    def expected(a):
        p, first = offers[a // 3]
        reward = 0
        for miss1, miss2 in product((0, 1), repeat=2):
            q, second = future(a, miss1)
            mass = (16 - p if miss1 else p) * (16 - q if miss2 else q)
            payoff = 10 * (-2 if miss1 else first) + 9 * (-2 if miss2 else second)
            reward += mass * (payoff + 38)
        return reward

    def sample(a, r):
        p, first = offers[a // 3]
        miss = r.uniform(16) >= p
        q, second = future(a, miss)
        return (
            38
            + 10 * (-2 if miss else first)
            + 9 * (second if r.uniform(16) < q else -2)
        )

    return 228, 256 * 228, expected, sample


def environment(task, rng):
    if task == "stock":
        return stock(rng)
    if task == "dispatch":
        return dispatch(rng)
    if task == "spike":
        return (
            1,
            4,
            lambda a: 3 if a == 0 else 2,
            lambda a, r: int(r.uniform(4) < (3 if a == 0 else 2)),
        )
    require(task == "dense", "task")
    means = [rng.uniform(769) + 128 for _ in range(256)]
    return 1024, 1024, means.__getitem__, lambda a, r: means[a] + r.uniform(257) - 128


def thirding(b, take, rank):
    cells = defaultdict(list)
    used = 0
    next_arm = 0
    base = 1.7281632013
    while used < b:
        for level, j in sorted(cells, reverse=True):
            box = cells[level, j]
            if len(box) < 3:
                continue
            high = cells[level + 1, 0]
            side = cells[level, j + 1]
            if max(len(high), len(side)) == 3:
                continue
            best, mid, _ = sorted(box, key=rank)
            del cells[level, j]
            high.append(best)
            side.append(mid)
            count = ceil(base ** (level + 1))
            for _ in range(count):
                take(best)
            used += count
            if used == b:
                break
        if used < b and len(cells[0, 0]) < 3:
            cells[0, 0].append(next_arm)
            take(next_arm)
            next_arm += 1
            used += 1
    require(used == b, "incomplete promotion")
    return min(cells[max(k for k, v in cells.items() if v and k[1] == 0)], key=rank)


def flat(name, width, trace):
    sums = Counter()
    counts = Counter()
    read = iter(trace)

    def take(arm):
        i, x = next(read)
        require(arm == i, f"{name} pull mismatch")
        counts[i] += 1
        sums[i] += x

    def rank(i):
        return -Fraction(sums[i], counts[i]), i

    if name == "B3":
        return thirding(len(trace), take, rank)
    remaining = len(trace)
    active = list(range(width))
    passes = 1
    while remaining:
        for i in (active * passes)[:remaining]:
            take(i)
            remaining -= 1
        if name == "ASH" and remaining:
            active = sorted(active, key=rank)[: (len(active) + 1) // 2]
            passes *= 2
            if len(active) == 1:
                active = list(range(width))
                passes = 1
    return min(counts, key=rank)


def verify(panel, rec, sets):
    task, index, scale, den, clock, labels, decisions = rec
    width = c.WIDTHS[task]
    require(all(0 <= t for t in clock), "negative time")

    def seed(role):
        text = f"thirds:{c.SEEDS[panel]}:{task}:{index}:{role}"
        return int.from_bytes(sha256(text.encode()).digest()[:8], "big")

    slots = Events(seed("permutation")).permute(range(width))
    unit, total, expected, sample = environment(task, Events(seed("law")))
    require((scale, den) == (unit, total), "normalization")
    require(labels == [expected(a) for a in slots], "mismatched expected return")
    final = panel in ("a", "b")
    tests = [
        (b, name)
        for b in c.BUDGETS
        for name in (c.METHODS if final else [f"K{k}" for k in sets[task, b]])
    ]
    require(Events(seed("order")).permute(tests) == list(decisions), "schedule")
    draws = seed("draws")
    cache = {}
    outcomes = {}
    seen = {}
    for (b, name), (pick, initial, elapsed, raw) in decisions.items():
        trace = []
        counts = Counter()
        for entry in raw.split():
            i, x = map(int, entry.split(b":"))
            require(0 <= i < width, "slot")
            key = draws ^ (i << 32) ^ counts[i]
            if key not in cache:
                cache[key] = sample(slots[i], Events(key))
            require(cache[key] == x and 0 <= x <= unit, "draw")
            trace.append((i, x))
            counts[i] += 1
        require(len(trace) == b and counts[pick] > 0, "budget or unseen choice")
        require(elapsed > 0 and initial == int(name not in FLAT), "accounting")
        if name in FLAT:
            require(flat(name, width, trace) == pick, "wrong flat recommendation")
        if name in ("B3", "Matched"):
            require(
                set(counts) == set(range(26 if b == 64 else 140)), "coverage mismatch"
            )
        observed = (trace, pick)
        if name.startswith("K"):
            cap = int(name[1:])
        else:
            cap = {
                "Tuned": sets[task, b][0],
                "T16": 16,
                "Matched": 26 if b == 64 else 140,
                "Adaptive": 16 if b == 64 else 73,
                "Resume": 16 if b == 64 else None,
            }.get(name)
        if cap:
            require(set(counts) == set(range(cap)), "halving coverage")
            require(seen.setdefault((b, cap), observed) == observed, "coincident rules")
        outcomes[b, name] = observed
    if final:
        for name in (*FLAT, "Resume"):
            require(
                outcomes[512, name][0][:64] == outcomes[64, name][0], "unmatched prefix"
            )
        require(outcomes[64, "ASH"] == outcomes[64, "Cycle"], "short scan")
    return outcomes
