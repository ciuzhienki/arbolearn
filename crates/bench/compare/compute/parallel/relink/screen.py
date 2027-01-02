"""Integer dynamic programs for label moments and terminal decision probabilities."""

import sys
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from statistics import mean
from typing import NamedTuple

HORIZON = 32
FLAGS = tuple(product((0, 1), repeat=2))
MODES = ((1, 8), (4, 4), (8, 1))
METHODS = ("Path", "Pool", "Table", "Single", "Present")
DEN = (8 * 64) ** 2
SCALE = 120


class Law(NamedTuple):
    label: Q
    second: Q
    choose: Q
    tie: Q


class Score(NamedTuple):
    bias: Q
    mse: Q
    choose: Q
    tie: Q
    success: Q
    regret: Q


def sign(x):
    return (x > 0) - (x < 0)


def moves(cues, odds, q):
    """Aggregate successful mode updates and failed attempts in each slot."""
    steps = {}
    for modes in FLAGS:
        ways = Counter()
        for follow, update in product(FLAGS, repeat=2):
            weight = 1
            target = []
            new = []
            for i in (0, 1):
                action = cues[i] if follow[i] else 1 - cues[i]
                weight *= q if follow[i] else 8 - q
                weight *= odds[action] if update[i] else 64 - odds[action]
                target.append(6 if follow[i] else 2)
                new.append(action if update[i] else modes[i])
            ways[tuple(new), follow[1] - follow[0], tuple(target)] += weight
        if sum(ways.values()) != DEN:
            raise ArithmeticError("transition mass")
        steps[modes] = [(*k, count) for k, count in ways.items() if count]
    return steps


def meet(cues, modes):
    return cues[0] == cues[1] and modes[0] == modes[1]


def multiplier(method, target, q, merged):
    """Numerator of each factor, including division by two at a meeting."""
    if method == "Table":
        size = 2 if merged and target[0] != target[1] else 1
        weights = [SCALE * size * x // 8 for x in target]
    elif method in ("Path", "Pool"):
        weights = [SCALE * x // (q if x == 6 else 8 - q) for x in target]
    else:
        # Present has zero gap once the two unit incoming masses meet.
        weights = [SCALE, SCALE]
    return [w // 2 for w in weights] if merged else weights


def moments(steps, cues, q, depth, method):
    """Carry both signed coefficients and the three entries of their outer product."""
    active = {(0, 1): [-1, 1, 1, -1, 1]}
    for _ in range(depth):
        later = defaultdict(lambda: [0] * 5)
        for modes, items in active.items():
            a, b, aa, ab, bb = items
            merged = method not in ("Path", "Single") and meet(cues, modes)
            if merged:
                a = b = a + b
                aa = ab = bb = aa + 2 * ab + bb
            for new, _, target, count in steps[modes]:
                u, v = multiplier(method, target, q, merged)
                dest = later[new]
                dest[0] += count * u * a
                dest[1] += count * v * b
                dest[2] += count * u * u * aa
                dest[3] += count * u * v * ab
                dest[4] += count * v * v * bb
        active = later
    return active


def signs(steps, cues, depth, grouped):
    """Track the difference in follow counts until the first meeting."""
    active = {((0, 1), False, 0): 1}
    for _ in range(depth):
        later = Counter()
        for (modes, frozen, delta), count in active.items():
            shared = grouped and (frozen or meet(cues, modes))
            for new, change, _, weight in steps[modes]:
                later[new, shared, sign(delta) if shared else delta + change] += (
                    count * weight
                )
        active = later
    if sum(active.values()) != DEN**depth:
        raise ArithmeticError("decision mass")
    return active


def conditional(steps, cues, q, depth):
    """Condition on both cues and both types, then sum public histories."""
    counts = {g: signs(steps, cues, depth, g) for g in (False, True)}
    result = {}
    for method in METHODS:
        grouped = method not in ("Path", "Single")
        weighted = method == "Table" or (method in ("Path", "Pool") and q < 6)
        values = moments(steps, cues, q, depth, method)
        for hidden in FLAGS:
            first = second = 0
            for (i, j), (a, b, aa, ab, bb) in values.items():
                u, v = int(i == hidden[0]), int(j == hidden[1])
                first += u * a + v * b
                second += u * aa + 2 * u * v * ab + v * bb
            decisions = Counter()
            for ((i, j), shared, delta), n in counts[grouped].items():
                u, v = int(i == hidden[0]), int(j == hidden[1])
                tilt = sign(delta) if weighted else 0
                if shared:
                    decision = tilt if u or v else 0
                else:
                    decision = tilt if u and v else v - u
                decisions[decision] += n
            result[hidden, method] = Law(
                Q(first, (SCALE * DEN) ** depth),
                Q(second, (SCALE**2 * DEN) ** depth),
                Q(2 * decisions[1] + decisions[0], 2 * DEN**depth),
                Q(decisions[0], DEN**depth),
            )
    return result


@cache
def panel(odds, q, depth):
    if q not in (4, 5, 6):
        raise ValueError("unsupported proposal")
    return {cues: conditional(moves(cues, odds, q), cues, q, depth) for cues in FLAGS}


def prior(theta, accuracy, hidden, cue):
    return Q(theta if hidden else 8 - theta, 8) * Q(
        accuracy if cue == hidden else 4 - accuracy, 4
    )


def oracle(theta, accuracy, odds, depth):
    """Population success from each mode. Also derive an extra-access control."""
    target = [Q(0), Q(0)]
    positive = negative = Q(0)
    for z, y in FLAGS:
        mass = prior(theta, accuracy, z, y)
        one = Q(3 if y else 1, 4)
        to_one, to_zero = one * odds[1] / 64, (1 - one) * odds[0] / 64
        stay = 1 - to_one - to_zero
        for mode in (0, 1):
            level = Q(mode)
            for _ in range(depth):
                level = to_one + stay * level
            target[mode] += mass * (level if z else 1 - level)
        if z:
            positive += mass * stay**depth
        else:
            negative += mass * stay**depth
    delta = positive - negative
    if target[1] - target[0] != delta:
        raise ArithmeticError("population gap")
    return target, Law(
        delta, positive + negative, (1 + delta) / 2, 1 - positive - negative
    )


def combined(theta, accuracy, odds, q, depth):
    grouped = panel(odds, q, depth)
    aggregate = {m: [Q(0)] * 4 for m in METHODS}
    for (z, w), (y, v) in product(FLAGS, repeat=2):
        mass = prior(theta, accuracy, z, y) * prior(theta, accuracy, w, v)
        for m in METHODS:
            for i, value in enumerate(grouped[y, v][(z, w), m]):
                aggregate[m][i] += mass * value
    return {m: Law(*values) for m, values in aggregate.items()}


def score(target, values):
    gap = target[1] - target[0]
    success = target[0] + gap * values.choose
    return Score(
        values.label - gap,
        values.second - 2 * gap * values.label + gap**2,
        values.choose,
        values.tie,
        success,
        max(target) - success,
    )


def cases():
    for accuracy, theta, odds in product((3, 2, 1), (3, 5), MODES):
        target, common = oracle(theta, accuracy, odds, HORIZON)
        gap = target[1] - target[0]
        for q in (4, 5, 6):
            laws = combined(theta, accuracy, odds, q, HORIZON)
            for m, values in laws.items():
                stats = score(target, values)
                if m in ("Path", "Pool") and stats.bias:
                    raise ArithmeticError("biased absolute estimate")
                if stats.mse < 0 or stats.regret < 0:
                    raise ArithmeticError("negative loss")
                yield accuracy, theta, *odds, q, m, gap, stats
            if laws["Pool"].second > laws["Path"].second:
                raise ArithmeticError("variance increase")
        yield accuracy, theta, *odds, 6, "Common", gap, score(target, common)


def display(identifier, values):
    print(*identifier, *(f"{float(value):.10g}" for value in values), sep="\t")


def main():
    if sys.argv[1:] == ["--cells"]:
        print(
            "accuracy4",
            "type8",
            "rate0",
            "rate1",
            "follow8",
            "rule",
            "gap",
            *Score._fields,
            sep="\t",
        )
        for *keys, gap, stats in cases():
            display(keys, (gap, *stats))
    elif not sys.argv[1:]:
        print("accuracy4", "follow8", "rule", *Score._fields, sep="\t")
        groups = defaultdict(list)
        for accuracy, _, _, _, q, method, _, stats in cases():
            groups[accuracy, q, method].append(stats)
        for key, entries in groups.items():
            display(key, map(mean, zip(*entries, strict=True)))
    else:
        raise SystemExit("usage: python3 -BS screen.py [--cells]")


if __name__ == "__main__":
    main()
