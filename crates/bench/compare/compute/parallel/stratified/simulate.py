"""Check signed draws, opaque labels, and greedy decisions independently."""

from functools import cache
from hashlib import sha256
from math import comb, fsum, hypot, log, sqrt
from random import Random

from allocation import EPS, uncapped_degree
from exact import LAWS, SAFE, emit, grid, target

ROUNDS = 128
NAMES = ("Split", "Equal", "Halves", "Shared")


def seed(key, i, stream):
    text = "/".join(map(str, ("stratified-v1", *key, i, stream)))
    return int.from_bytes(sha256(text.encode("ascii")).digest(), "big")


class Simulator:
    def __init__(self, key, i):
        self.budget, self.price, _, name = key
        self.law = LAWS[name]
        self.label_rng = Random(seed(key, i, "label"))
        self.sign_rng = Random(seed(key, i, "sign"))
        self.labels = self.signs = 0

    def open(self):
        """Only the resulting sign callback reaches the estimator."""
        if self.budget < self.price:
            raise ArithmeticError("no credit for label")
        self.budget -= self.price
        self.labels += 1
        ticket = self.label_rng.getrandbits(4)
        for mass, q in self.law:
            if ticket < mass:
                break
            ticket -= mass
        else:
            raise ValueError("incomplete label distribution")

        def sign():
            if self.budget < 1:
                raise ArithmeticError("no credit for sign")
            self.budget -= 1
            self.signs += 1
            return self.sign_rng.getrandbits(4) < q

        return sign


def policy(x, t):
    return 0.5 * (1 + x / (t + hypot(x, t)))


def local(x, t):
    return x * policy(x, t)


def product(k, n, j):
    """Count balanced pairs directly."""
    if min(k, n - k) < j:
        return 0.0
    return 4**j * comb(k, j) * comb(n - k, j) / (comb(n, 2 * j) * comb(2 * j, j))


@cache
def value(rule, k, n, t):
    x = (2 * k - n) / n
    c = hypot(t, 1)
    d = 1 / (c + t)
    if rule == "Power":
        return (x + d * (1 - product(k, n, n // 2))) / 2
    if rule == "Paired":
        terms = []
        coeffs = []
        coefficient = 1 / (2 * c)
        for j in range(1, n // 2 + 1):
            terms.append(coefficient * product(k, n, j))
            coeffs.append(coefficient)
            coefficient *= (2 * j - 1) / ((2 * j + 2) * c * c)
        tail = max(0.0, d - fsum(coeffs))
        terms.append(tail * product(k, n, 1))
        return (x + d - fsum(terms)) / 2 + min(d**3 / 4, tail) / 4
    if rule == "Half" and n > 1:
        m = n // 2
        coarse = fsum(
            local((2 * r - m) / m, t) * (comb(m, r) * comb(m, k - r) / comb(n, k))
            for r in range(max(0, k - m), min(m, k) + 1)
        )
        return local(x, t) - coarse
    if rule in ("Half", "Plain"):
        return local(x, t)
    if rule == "Delete":
        deleted = k * local((2 * k - n - 1) / (n - 1), t)
        deleted += (n - k) * local((2 * k - n + 1) / (n - 1), t)
        return n * local(x, t) - (n - 1) * deleted / n
    return local((2 * k - n) / (n + 2 * float(rule)), t)


def estimate(plan, open_label, t):
    parts = [plan.offset]
    for group in plan.groups:
        subtotal = 0.0
        for _ in range(group.labels):
            draw = open_label()
            positives = sum(draw() for _ in range(group.n))
            subtotal += value(group.rule, positives, group.n, t)
        parts.append(group.weight * subtotal / group.labels)
    return fsum(parts)


def uncapped(open_label, down, t):
    """Requires an unrestricted simulator and an independent walk."""
    n = 2 * uncapped_degree(down)
    draw = open_label()
    return value("Power", sum(draw() for _ in range(n)), n, t)


def run(data):
    totals = {name: [0.0] * 7 for name in NAMES}
    cap = gap_squared = 0
    for key, plans, _ in data:
        budget, price, t, law = key
        truth = target(law, t)
        gap = abs(truth - SAFE)
        target_p = policy(truth - SAFE, t)
        gap_squared += gap * gap
        cap += budget
        for name in NAMES:
            expected = plans[name].costs(price)
            row = totals[name]
            for i in range(ROUNDS):
                sim = Simulator(key, i)
                x = estimate(plans[name], sim.open, t)
                if (sim.labels, sim.signs, budget - sim.budget) != expected[:3]:
                    raise ArithmeticError("charge mismatch")
                wrong = (truth > SAFE + EPS) != (x > SAFE + EPS)
                loss = gap * wrong
                row[0] += (x - truth) ** 2
                row[1] += wrong
                row[2] += loss
                row[3] += loss >= SAFE - EPS
                row[4] += abs(policy(x - SAFE, t) - target_p)
                row[5] += sim.labels
                row[6] += sim.signs
    count = ROUNDS * len(data)
    radius = sqrt(2 * log(2 * 3 / 0.05) * gap_squared / (count * len(data)))
    emit("cases", "rounds", "decisions_per_rule", "combined_cap_per_rule")
    emit(len(data), ROUNDS, count, cap * ROUNDS)
    emit("name", "mse", "wrong", "regret", "severe", "policy_mae", "labels", "signs")
    for name, row in totals.items():
        emit(name, *(x / count for x in row[:5]), *map(int, row[5:]))
    emit("control", "regret_change", "low", "high")
    for name in NAMES[1:]:
        delta = (totals["Split"][2] - totals[name][2]) / count
        emit(name, delta, delta - radius, delta + radius)


if __name__ == "__main__":
    run(list(grid()))
