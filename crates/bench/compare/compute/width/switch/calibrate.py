# usage: calibrate.py [--check]
"""Inspect a post-selection anomaly and estimate power without any model calls."""

import argparse
import math
import random
import statistics

import policy
from plan import require
from selection import prior, source

N = 65_536
REPEATS = 1_024
NAMES = ("cap150", "shared", "greedy", "price")
COLUMNS = "method predicted affected expected_count allowance sd flag drift sum_risk predicted_gain stable_gain drift_gain"
POWER = "scenario risk gain fixed risk_gain joint"


def source_tail():
    probabilities = []
    observed = 0
    for name in ("dev", "validation"):
        for items, values in source(name, None):
            mask = policy.fixed(items, "cap", 150)
            probabilities.append(1 - policy.survival(items, mask) / policy.FULL)
            observed += any(
                d < -0.5 and mask >> i & 1 for i, (_, d) in enumerate(values)
            )
    weights = [1.0]
    for p in probabilities:
        weights = [
            (1 - p) * a + p * b
            for a, b in zip([*weights, 0.0], [0.0, *weights], strict=True)
        ]
    return [
        len(probabilities),
        observed,
        math.fsum(probabilities),
        math.fsum(weights[observed:]),
    ]


def menu(u):
    rates = [u() for _ in range(32)]
    counts = [sum(u() < p for _ in range(32)) for p in rates]
    order = sorted(range(32), key=lambda i: -counts[i])
    pick = order[int(u() * counts.count(max(counts)))]
    paid = [sum(u() < rates[i] for _ in range(16)) for i in order[:8]]
    winner = max(
        zip(order[:8], paid, strict=True), key=lambda pair: counts[pair[0]] + pair[1]
    )[0]
    item = policy.evidence(counts, paid, pick, winner)
    a, b, c, d = u(), u(), u(), u()
    before = rates[winner] - rates[pick]
    after = (b if a < 1 / 32 else rates[winner]) - (d if c < 1 / 32 else rates[pick])
    return item, 9 * before, 9 * after if winner != pick else 0.0


def effect(mask, deltas):
    values = [d if mask >> i & 1 else 0.0 for i, d in enumerate(deltas)]
    return int(min(values) < -0.5), math.fsum(values) / 8


def simulate():
    u = random.Random("switch-calibration-1").random
    samples = []
    totals = {k: [0.0] * 9 for k in NAMES}
    for seed in range(N):
        items, x, y = zip(*(menu(u) for _ in range(8)), strict=True)
        rules = policy.policies(items, 150, 2, seed)
        for name in NAMES:
            m = rules["cap" if name == "cap150" else name]
            r = 1 - policy.survival(items, m) / policy.FULL
            s, g = effect(m, x)
            t, h = effect(m, y)
            active = [v for j, v in enumerate(items) if m >> j & 1]
            row = totals[name]
            row[0] += r
            row[1] += s
            row[2] += r * (1 - r)
            row[3] += t
            row[4] += sum(v.risk for v in active)
            row[5] += sum(v.gain for v in active)
            row[6] += g
            row[7] += h
            row[8] += len(active)

        def outcomes(d, rules=rules):
            event, gain = effect(rules["shared"], d)
            return (
                event,
                gain,
                gain - 0.5 * math.fsum(d) / 8,
                gain - effect(rules["price"], d)[1],
            )

        samples.append((*outcomes(x), *outcomes(y)))
    return totals, samples


def passes(risk, zero, half, price):
    def gain(x, margin):
        a, b = math.fsum(x[:2048]) / 2048, math.fsum(x[2048:]) / 2048
        if (
            min(a, b) <= margin
            or x[:2048].count(x[0]) == 2048
            or x[2048:].count(x[2048]) == 2048
        ):
            return False
        mu = (a + b) / 2
        var = math.fsum((v - mu) ** 2 for v in x) / 4095
        return mu - prior.Z * math.sqrt(var / 4096) > margin

    a = sum(risk) <= 171 and max(sum(risk[:2048]), sum(risk[2048:])) <= 102
    b = gain(zero, 0.005) and gain(half, 0)
    c = gain(price, 0)
    return a, b, c, a and b, a and b and c


def report():
    source_stats = source_tail()
    totals, samples = simulate()
    rows = []
    for name, (r, s, v, t, rs, g, x, y, k) in totals.items():
        sd = math.sqrt(v)
        excess = max(s - r, r - k / 10_000 - s)
        rows.append(
            [
                name,
                r / N,
                int(s),
                r,
                k / 10_000,
                sd,
                int(excess > 4 * sd),
                int(t),
                rs / (10_000 * N),
                9 * g / (850 * 8 * N),
                x / N,
                y / N,
            ]
        )
    u = random.Random("switch-power-1").random
    stable = []
    drift = []
    for _ in range(REPEATS):
        columns = tuple(zip(*(samples[int(N * u())] for _ in range(4096)), strict=True))
        stable.append(passes(*columns[:4]))
        drift.append(passes(*columns[4:]))
    power = []
    for mode, results in (("stable", stable), ("drift", drift)):
        power.append([mode, *map(statistics.fmean, zip(*results, strict=True))])
    joint = statistics.fmean(
        a[-1] and b[-1] for a, b in zip(stable, drift, strict=True)
    )
    return (
        prior.render("source_pools affected expected upper_tail", [source_stats])
        + prior.render(COLUMNS, rows)
        + prior.render(POWER, power)
        + prior.render(
            "pools uniforms replicates both", [[N, 9512 * N, REPEATS, joint]]
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = report()
    if args.check:
        require(
            (policy.HERE / "calibration.txt").read_text() == result,
            "calibration mismatch",
        )
    print(result, end="")
