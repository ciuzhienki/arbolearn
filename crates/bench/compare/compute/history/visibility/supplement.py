# usage: python3 -BS supplement.py
"""Post hoc checks. The original calculators and results remain unchanged."""

import sys
from fractions import Fraction as Q
from math import ceil, fsum

from moments import triples
from visibility import (
    HIDDEN,
    LAST,
    LINEAR,
    PAIR,
    POINTS,
    PRECISION,
    SIGNS,
    ambiguity,
    forecasts,
    known,
    population,
    root_down,
)


def check(condition):
    if not condition:
        raise ValueError("inconsistent supplemental calculation")


def four_steps(rho, q, alt):
    """Exact one-record loss and upper bounds for more independent records."""

    def pairs(n):
        left = population(n, rho, q)
        right = population(n, rho, q, alt)
        for h, (p, values) in left.items():
            yield p, right[h][0], (values[HIDDEN] - values[alt]) ** 2

    def up(x):
        return root_down(x) + Q(1, PRECISION)

    training = tuple(pairs(4))
    affinity = min(Q(1), sum(up(p * s) for p, s, _ in training))
    exact_one = coefficient = improvement = Q(0)
    for p, s, diff in pairs(5):
        coefficient += up(p * s) * diff / 32
        for a, b, _ in training:
            exact_one += (p * a) * (s * b) * diff / (16 * (p * a + s * b))
            improvement += (
                (p * s * (a - b)) ** 2 * diff / (16 * (p + s) ** 2 * (p * a + s * b))
            )
    zero = ambiguity(5, rho, q, alt)[2]
    check(zero - exact_one == improvement)
    check(0 < exact_one < zero)
    check(exact_one <= coefficient * affinity)
    upper = [coefficient * affinity**n for n in (48, 192)]
    check(0 < upper[1] < upper[0] < zero)
    return exact_one, upper


def bit_losses(rho, q):
    """Search all successive maps of a bit and a sign to a new bit."""
    states = {(Q(0), Q(0))}
    for t in range(5):
        following = set()
        live = Q(0)
        for p, s in states:
            events = [
                ((m + u * v) / 2, rho * (v + q * u * m) / 2)
                for m, v in ((p, s), (1 - p, -s))
                for u in SIGNS
            ]
            if t == 4:
                live = max(live, sum(v * v / m for m, v in events if m))
            # Swapping bit names exchanges a subset and its complement.
            options = [(Q(0), Q(0))]
            for x, y in events[:3]:
                options += [(m + x, v + y) for m, v in options]
            following.update(options)
        states = following
    stored = max(s * s / (p * (1 - p)) for p, s in states if 0 < p < 1)
    pair, _, _, zero, offline = known(population(5, rho, q))
    sequential, with_sign = zero - stored / 8, zero - live / 8
    check(0 <= offline <= sequential)
    check(0 <= with_sign <= min(sequential, pair))
    return offline, sequential, with_sign, pair


def fitted_check(rho, q, count, shrink):
    """Use the same calibration distribution for all three possible laws."""
    weights = triples(count, rho, q, Q)
    histories = [population(5, rho, q, law) for law in (HIDDEN, PAIR, LINEAR)]
    check(weights[1, 1] == ((1 + 2 * rho * q + rho**2 * q) / 4) ** count)
    total = [[] for _ in range(12)]
    for (decay, strength), prob in weights.items():
        # This sensitivity multiplies both *fitted* moments by one fixed factor.
        # It leaves decay unchanged and pulls the signal strength toward zero.
        if shrink:
            strength *= Q(count, count + 1)
        *_, row = forecasts(5, float(decay), float(strength))
        for law, truth in enumerate(histories):
            for role in (HIDDEN, PAIR, LINEAR, LAST):
                risk = fsum(
                    float(p) * (float(g[law]) - f[role]) ** 2
                    for (p, g), f in zip(truth.values(), row, strict=True)
                )
                total[4 * law + role].append(float(prob) * risk / 8)
    unit = sum(m for (_, k), m in weights.items() if k == 1)
    return float(unit) if not shrink else 0.0, tuple(fsum(items) for items in total)


def main():
    print("point other one_record upper48 upper192")
    for name in ("Strong", "Middle"):
        rho, r = POINTS[name]
        for label, alt in (("Pair", PAIR), ("Linear", LINEAR)):
            loss, upper = four_steps(rho, r * r, alt)
            print(
                name,
                label,
                f"{float(loss):.10f}",
                *(f"{ceil(x * 10**8) / 10**8:.8f}" for x in upper),
            )
    print("point offline_bit sequential_bit bit_with_sign pair")
    for name, (rho, r) in POINTS.items():
        print(name, *(f"{float(x):.10f}" for x in bit_losses(rho, r * r)))
    print("Strong triples shrink unit_q truth hidden pair linear last")
    rho, r = POINTS["Strong"]
    for count in (4, 64):
        for shrink in (False, True):
            mass, loss = fitted_check(rho, r * r, count, shrink)
            for i, name in enumerate(("Hidden", "Pair", "Linear")):
                print(
                    count,
                    int(shrink),
                    f"{mass:.8f}",
                    name,
                    *(f"{x:.10f}" for x in loss[4 * i : 4 * i + 4]),
                )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS supplement.py")
    main()
