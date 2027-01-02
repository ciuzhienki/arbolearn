"""Independent reconstruction of labels, training histories, probes, and payments."""

from collections import Counter
from itertools import product
from math import sqrt
from typing import NamedTuple

MASK = (1 << 64) - 1
END = "ACCDBCDE"
MENUS = ("primitive", "terminal", "raw", "single", "positive", "direct", "ties", "full")
COSTS = dict(zip(MENUS, (0, 98, 72, 268, 268, 268, 268, 268), strict=True))
WINDOWS = (1, 4, 48, 0)
BONUSES = (0, 0.25, 1)
LAWS = {
    "stable": ((75, 75, 75), 5, "AB"),
    "reversal": ((85, 15, 15), 5, "AB"),
    "drift": ((90, 10, 70), 13, "AB"),
    "shift": ((65, 25, 85), 9, "AE"),
}


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def choices():
    return product(MENUS, WINDOWS, BONUSES)


def rotate(x, n):
    return ((x << n) & MASK) | (x >> (64 - n))


class Draw:
    """Reproduce the library's `xoshiro256++` stream from a single history seed."""

    def __init__(self, seed):
        words = []
        for _ in range(4):
            seed = (seed + 0x9E3779B97F4A7C15) & MASK
            x = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
            words.append(x ^ (x >> 31))
        self.words = words

    def __call__(self, limit):
        while True:
            a, b, c, d = self.words
            value = (rotate((a + d) & MASK, 23) + a) & MASK
            c ^= a
            d ^= b
            self.words = a ^ d, b ^ c, c ^ ((b << 17) & MASK), rotate(d, 45)
            product = value * limit
            if (product & MASK) >= (1 << 64) % limit:
                return product >> 64

    def graph(self):
        labels = list(range(12))
        for i in range(11, 0, -1):
            j = self(i + 1)
            labels[i], labels[j] = labels[j], labels[i]
        flips = [self(2) for _ in range(7)]
        routes = []
        for x, y, z in product(range(2), repeat=3):
            lane = x ^ flips[0]
            gate = lane * 2 + (y ^ flips[1 + lane])
            routes.append(gate * 2 + (z ^ flips[3 + gate]))
        return routes, labels

    def demonstrations(self, source, quality):
        paths = []
        learner = 0
        for i in range(24):
            if i < 8:
                start = 4 * self(2)
                route = start if self(100) < quality else start + self(4)
                plan = source.index(route)
            elif i < 16:
                plan = learner
            else:
                plan = self(8)
            hit = self(100) >= 15 and source[plan] in (0, 4)
            if 8 <= i < 16 and not hit and not any(x > 7 for x in paths[8:]):
                learner += 1
            paths.append(plan + 8 * hit)
        return paths

    def probes(self, routes, flip):
        wrong = [sum(self(100) < flip for _ in range(7)) >= 4 for _ in range(14)]
        return "".join(
            END[p ^ wrong[6 + (p & ~1) + (i & 1)]] for i, p in enumerate(routes)
        )

    def stages(self, routes, law, horizon):
        odds, flip, paid = LAWS[law]
        for t in range(8 * horizon):
            cue = self(2)
            guarded = cue ^ (self(100) >= odds[3 * (t % horizon) // horizon])
            reverse = self(100) < flip
            yield (
                cue,
                tuple(
                    -2
                    if END[plan ^ reverse] not in paid
                    else -1
                    if i // 4 == guarded
                    else 2
                    for i, plan in enumerate(routes)
                ),
            )


def match_routes(source, target):
    # Identify a leaf by its degree, its sibling's degree, and the degrees at the other gate on the same lane.
    def keys(terminals):
        counts = Counter(terminals)
        degrees = [counts[x] for x in terminals]
        return {
            (d, degrees[i ^ 1], tuple(sorted((degrees[i ^ 2], degrees[i ^ 3])))): i
            for i, d in enumerate(degrees)
        }

    left, right = keys(source), keys(target)
    if len(left) != 8 or left.keys() != right.keys():
        return None
    return tuple(right[key] for key in left)


def library(source, labels, paths):
    counts = Counter(paths)
    # Only the two unique delivery routes can be recurring successful trajectories in this graph.
    candidates = []
    positive = 0
    for route in (0, 4):
        i = source.index(route)
        wins, losses = counts[i + 8], counts[i]
        if wins >= 2:
            positive |= 1 << i
            if wins > losses:
                candidates.append(
                    ((losses - wins) / (wins + losses), labels[7 + route // 4], i)
                )
    ids = [1 << row[-1] for row in sorted(candidates)]
    return sum(ids), ids[0] if ids else 0, positive


def make_menus(paths, observed, mapping, slots):
    full, first, positive = slots
    counts = Counter(paths)
    indices = tuple(range(8))
    neutral = (0.5,) * 8
    groups = tuple(observed.index(x) for x in observed)

    def matched(bits):
        return sum(1 << t for s, t in enumerate(mapping or ()) if bits & (1 << s))

    def optimistic(bits):
        return tuple(1.0 if bits & (1 << i) else 0.5 for i in indices), indices, 0

    direct = list(neutral)
    for i, j in enumerate(mapping or ()):
        direct[j] = (counts[8 + i] + 1) / (counts[8 + i] + counts[i] + 2)
    return {
        "primitive": (neutral, indices, 0),
        "terminal": (neutral, groups, 0),
        "raw": optimistic(full),
        "single": optimistic(matched(first)),
        "positive": optimistic(matched(positive)),
        "direct": (tuple(direct), indices, 0),
        "ties": (neutral, indices, matched(full)),
        "full": optimistic(matched(full)),
    }


class Case(NamedTuple):
    prefix: list
    menus: dict
    tapes: list
    counts: tuple


def cases(seed, blind):
    rng = Draw(seed)
    source, labels = rng.graph()
    target, _ = rng.graph()
    quality = 35 if seed % 2 else 90
    paths = rng.demonstrations(source, quality)
    slots = library(source, labels, paths)
    encoded = "".join(format(p, "x") for p in paths)
    original = rng.probes(source, 0)
    wins = tuple(sum(x > 7 for x in paths[i : i + 8]) for i in (0, 8, 16))
    for law in ("stable", "drift", "shift") if blind else ("stable", "reversal"):
        observed = rng.probes(target, LAWS[law][1])
        mapping = match_routes(original, observed)
        order = "".join(map(str, mapping)) if mapping else "-"
        right = sum(source[s] == target[t] for s, t in enumerate(mapping or ()))
        menus = make_menus(paths, observed, mapping, slots)
        used = menus["ties"][2]
        paid = sum(END[target[i]] in LAWS[law][2] for i in range(8) if used & (1 << i))
        counts = (
            *wins,
            *(int(slots[0].bit_count() == n) for n in range(3)),
            int(slots[0] != slots[2]),
            int(mapping is None),
            int(mapping is not None and right != 8),
            used.bit_count(),
            paid,
        )
        for h in (12, 48):
            prefix = [seed, law, h, 170, 98, encoded, *slots, order, right]
            yield Case(
                list(map(str, prefix)), menus, list(rng.stages(target, law, h)), counts
            )


def policy(menu, window, bonus, stages):
    prior, groups, preferred = menu
    attempts, delivered = [0] * 8, [0] * 8
    seen = []
    weights = [1.0] * 3
    plans = []
    for cue, values in stages:
        if window:
            tail = seen[-window:]
            belief = (1 + sum(tail)) / (2 + len(tail))
        else:
            probs = [
                (1 + sum(seen[-w:])) / (2 + min(len(seen), w)) for w in WINDOWS[:3]
            ]
            # Keep the order of the three additions across Python versions.
            a, b, c = weights
            belief = (a * probs[0] + b * probs[1] + c * probs[2]) / (a + b + c)
        guards = [0.0, 0.0]
        guards[cue], guards[1 - cue] = 4 - 3 * belief, 4 - 3 * (1 - belief)
        plan, peak = -1, -1
        for i, group in enumerate(groups):
            n = attempts[group]
            estimate = (delivered[group] + 2 * prior[i]) / (2 + n)
            value = (estimate + bonus / sqrt(1 + n)) * guards[i // 4]
            if value > peak or (
                value == peak and (preferred >> i) & 1 and not (preferred >> plan) & 1
            ):
                plan, peak = i, value
        plans.append(str(plan))
        attempts[groups[plan]] += 1
        if values[plan] == -2:
            continue
        delivered[groups[plan]] += 1
        protected = plan // 4 if values[plan] < 0 else 1 - plan // 4
        seen.append(protected == cue)
        if not window:
            for j, p in enumerate(probs):
                weights[j] *= p if seen[-1] else 1 - p
    return "".join(plans)


class Result(NamedTuple):
    total: int
    wins: int
    misses: int
    tapes: tuple
    thirds: tuple


def score(field, stages, horizon):
    total, wins, misses, cost, plans = field.split(",")
    require(
        len(plans) == 8 * horizon and set(plans) <= set("01234567"), "plan encoding"
    )
    values = [
        rewards[plan - 48]
        for plan, (_, rewards) in zip(plans.encode(), stages, strict=True)
    ]
    counts = (sum(values), values.count(2), values.count(-2), 3 * len(values))
    require(tuple(map(str, counts)) == (total, wins, misses, cost), "score or cost")
    tapes = tuple(sum(values[i : i + horizon]) for i in range(0, len(values), horizon))
    block = horizon // 3
    phases = [sum(values[i : i + block]) for i in range(0, len(values), block)]
    thirds = tuple(sum(phases[i::3]) for i in range(3))
    return Result(*counts[:3], tapes, thirds)


def check(fields, case):
    require(
        fields[:11] == case.prefix, "seed, correspondence, discovery, or probe count"
    )
    h = int(fields[2])
    first = case.tapes[:h]
    predictions = {}
    resolved = {}
    results = {}
    for config, field in zip(choices(), fields[11:], strict=True):
        name, window, c = config
        key = case.menus[name], window, c
        if key not in predictions:
            predictions[key] = policy(*key, first)
        plans = field.rsplit(",", 1)[-1]
        require(plans[:h] == predictions[key], f"first tape {config}")
        if field not in resolved:
            resolved[field] = score(field, case.tapes, h)
        results[config] = resolved[field]
    return results
