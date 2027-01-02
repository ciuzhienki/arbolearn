"""Post hoc reward-origin sensitivity. No new trajectories or changed screen."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from statistics import mean

from screen import DEN, FLAGS, HORIZON, SCALE, cases, moments, moves, prior


def sign(d):
    return (d > 0) - (d < 0)


def vote(left, right, before, tail, tilted, centered):
    """before is None if the paths have never met. Both outcomes are binary."""
    last = sign(tail) if tilted else 0
    if before is None:
        if left != right:
            return right - left
        return last if left else -last if centered else 0
    prefix = sign(before) if tilted else 0
    if not centered:
        return prefix if left or right else 0
    return prefix * (2 * right - 1) * (1 if left == right else last)


@cache
def traces(cues, rates, q, group):
    """Keep the pre-meeting sign and a fresh count starting at the last meeting."""
    steps = moves(cues, rates, q)
    active = {((0, 1), None, 0): 1}
    meetings = Q(0)
    for t in range(HORIZON):
        later = Counter()
        for (state, prefix, tail), count in active.items():
            if group and state[0] == state[1] and cues[0] == cues[1]:
                meetings += Q(count, DEN**t)
                if prefix is None:
                    prefix = sign(tail)
                tail = 0
            for child, change, _, weight in steps[state]:
                later[child, prefix, tail + change] += count * weight
        active = later
    compressed = Counter()
    for (state, prefix, tail), count in active.items():
        compressed[state, prefix, sign(tail)] += count
    return compressed, meetings / HORIZON


@cache
def mass_error(cues, rates, q, rule):
    """Second moment of the gap when the terminal payoff is always one."""
    if rule in ("Single", "Present"):
        return Q(0)
    totals = moments(moves(cues, rates, q), cues, q, HORIZON, rule)
    square = sum(aa + 2 * ab + bb for _, _, aa, ab, bb in totals.values())
    return Q(square, (DEN * SCALE**2) ** HORIZON)


def decisions(a, theta, rates, q, rule):
    grouped = rule in ("Pool", "Present", "Table")
    tilted = rule == "Table" or (rule in ("Pool", "Path") and q < 6)
    distributions = (Counter(), Counter())
    square = together = reversals = Q(0)
    for y in FLAGS:
        paths, _ = traces(y, rates, q, grouped)
        visit = Q(0)
        for z in FLAGS:
            mass = prior(theta, a, z[0], y[0]) * prior(theta, a, z[1], y[1])
            visit += mass
            for (x, before, tail), count in paths.items():
                left, right = int(x[0] == z[0]), int(x[1] == z[1])
                raw = vote(left, right, before, tail, tilted, False)
                shifted = vote(left, right, before, tail, tilted, True)
                distributions[0][raw] += mass * count
                distributions[1][shifted] += mass * count
                if raw * shifted < 0:
                    reversals += mass * count
        square += visit * mass_error(y, rates, q, rule)
        together += visit * traces(y, rates, q, True)[1]
    follow = Q(q, 8)
    missing = (3 - 2 * follow) / 4 - together * follow * (1 - follow)
    results = []
    for votes in distributions:
        if votes.total() != DEN**HORIZON:
            raise ArithmeticError("decision mass")
        results.append(
            ((votes[1] + votes[0] / 2) / votes.total(), votes[0] / votes.total())
        )
    return *results, square, missing, reversals / DEN**HORIZON


def sensitivity():
    original = {
        (a, theta, x, y, q, rule): (gap, stats)
        for a, theta, x, y, q, rule, gap, stats in cases()
    }
    shifted = {}
    for key, (gap, stats) in original.items():
        a, theta, x, y, q, rule = key
        mate = (4 - a, 8 - theta, x, y, q, rule)
        opposite, other = original[mate]
        if gap != -opposite:
            raise ArithmeticError("reflected gap")
        if rule == "Common":
            choice, tie = stats.choose, stats.tie
            square, missing, reversals = Q(0), Q(3, 8), Q(0)
        else:
            old, (choice, tie), square, missing, reversals = decisions(
                a, theta, (x, y), q, rule
            )
            if old != (stats.choose, stats.tie):
                raise ArithmeticError(("original decision", key))
        bias = (stats.bias - other.bias) / 2
        mse = (stats.mse + other.mse) / 2 - square / 4
        regret = max(gap, 0) - choice * gap
        shifted[key] = bias, mse, choice, tie, regret, missing, reversals
        if mate in shifted:
            reflected = -bias, mse, 1 - choice, tie, regret, missing
            if shifted[mate][:6] != reflected:
                raise ArithmeticError(("centered symmetry", key))
        if mse < bias**2:
            raise ArithmeticError(("negative variance", key))
        invariant = rule in ("Single", "Present", "Common") or (
            q == 6 and rule in ("Path", "Pool")
        )
        expected = stats.bias, stats.mse, stats.choose, stats.tie, stats.regret
        if invariant and (shifted[key][:5] != expected or reversals or square):
            raise ArithmeticError(("invariant rule", key))
    if len(shifted) != 288:
        raise ArithmeticError("grid size")
    return original, shifted


def main():
    original, shifted = sensitivity()
    print(
        "accuracy4 follow8 rule abs_bias mse regret shifted_abs_bias shifted_mse shifted_regret missing reversals"
    )
    aggregate = defaultdict(list)
    for key, (gap, stats) in original.items():
        a, _, _, _, q, method = key
        bias, mse, _, _, regret, missing, reversals = shifted[key]
        aggregate[a, q, method].append(
            (
                abs(stats.bias),
                stats.mse,
                stats.regret,
                abs(bias),
                mse,
                regret,
                missing,
                reversals,
            )
        )
        if method == "Common":
            zero = (abs(gap), gap**2, abs(gap) / 2)
            aggregate[a, 0, "Zero"].append((*zero, *zero, None, Q(0)))
    for key, rows in aggregate.items():
        print(
            *key,
            *(
                "-" if c[0] is None else f"{float(mean(c)):.10g}"
                for c in zip(*rows, strict=True)
            ),
        )


if __name__ == "__main__":
    main()
