"""Exact synthetic checks for one batch of scored samples. No random draws."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import pairwise, product
from math import comb, exp, isqrt
from unittest import TestCase, main

LOW = (1, 2, 3, 5)
HIGH = (3, 4, 3, 9)
WEIGHT = (2, 3, 3, 6)


def unknown(low, high):
    if (
        len(low) != len(high)
        or not any(high)
        or any(lo < 0 or lo > hi for lo, hi in zip(low, high, strict=True))
    ):
        raise ValueError("invalid bounds")
    return frozenset(i for i, lo in enumerate(low) if lo < high[i])


def batch_law(low, high):
    """Sum all geometric lists, including infinitely many repetitions."""
    active = unknown(low, high)
    if not sum(low):
        return Counter({active: F(1)})

    @cache
    def visit(seen):
        law = Counter()
        remaining = active - seen
        # Integrate repeated upper-only tickets for already seen actions.
        denominator = sum(low) + sum(high[i] - low[i] for i in remaining)
        for i, value in enumerate(low):
            if value:
                law[seen | (active & {i})] += F(value, denominator)
        for i in remaining:
            for subset, p in visit(seen | {i}).items():
                law[subset] += F(high[i] - low[i], denominator) * p
        return law

    return visit(frozenset())


def clock_law(low, high):
    """Integrate the first lower clock time, independent of the ticket law."""
    active = unknown(low, high)
    if not sum(low):
        return Counter({active: F(1)})
    law = Counter()
    for j, rate in enumerate(low):
        if not rate:
            continue
        others = sorted(active - {j})
        for choices in product((0, 1, 2), repeat=len(others)):
            # Exclusion contributes exp(-d t), inclusion contributes 1-exp(-d t).
            paid = active & {j}
            denominator = sum(low)
            numerator = rate
            for i, term in zip(others, choices, strict=True):
                if term:
                    paid = paid | {i}
                if term != 1:
                    denominator += high[i] - low[i]
                if term == 2:
                    numerator = -numerator
            law[paid] += F(numerator, denominator)
    return law


def union(law, count):
    result = Counter({frozenset(): F(1)})
    for _ in range(count):
        later = Counter()
        for (left, p), (right, r) in product(result.items(), law.items()):
            later[left | right] += p * r
        result = later
    return result


def conditional(ticket, low, high, score):
    """Use a lookup only on queried coordinates. Last ticket always accepts."""
    label = Counter()
    left = F(1)
    for i in ticket[:-1]:
        if not low[i] <= score[i] <= high[i] or low[i] == high[i]:
            raise ValueError("invalid leading ticket")
        acceptance = F(score[i] - low[i], high[i] - low[i])
        label[i] += left * acceptance
        left *= 1 - acceptance
    label[ticket[-1]] += left
    return label


def moments(low, high, w, statistic):
    """Condition on the first ticket and solve the two scalar recurrences."""
    first = second = pending = pending2 = F(0)
    for lo, hi, exact, value in zip(low, high, w, statistic, strict=True):
        first += lo * value
        second += lo * value**2
        if hi > lo:
            p = F(exact - lo, hi - lo)
            first += (hi - lo) * p * value
            second += (hi - lo) * (p * value) ** 2
            pending += (hi - lo) * (1 - p)
            pending2 += (hi - lo) * (1 - p) ** 2
    mean = first / (sum(high) - pending)
    for lo, hi, exact, value in zip(low, high, w, statistic, strict=True):
        if hi > lo:
            p = F(exact - lo, hi - lo)
            second += 2 * (hi - lo) * p * (1 - p) * value * mean
    return mean, second / (sum(high) - pending2)


def reverse_bounds(scores, bits=96, prior=None, penalty=1):
    """Enclose the reverse KL probabilities using exact rational bisection."""
    masses = prior if prior is not None else (1,) * len(scores)
    weights = [F(p * penalty, sum(masses)) for p in masses]
    low = F(max(scores))
    high = low + penalty
    for _ in range(bits):
        mid = (low + high) / 2
        if sum(w / (mid - v) for w, v in zip(weights, scores, strict=True)) > 1:
            low = mid
        else:
            high = mid
    return tuple(
        (w / (high - v), w / (low - v)) for w, v in zip(weights, scores, strict=True)
    )


def contrast_bound(k, leader):
    cells = [
        reverse_bounds(row)[2]
        for row in ((0, 0, 0, leader), (1, 0, 0, leader), (1, 1, 0, leader))
    ]
    ll, hl, hh = cells
    lower = ll[0] ** k + hh[0] ** k - 2 * hl[1] ** k
    upper = ll[1] ** k + hh[1] ** k - 2 * hl[0] ** k
    return lower, upper


def mixed_identity(box):
    return sum(
        (-1) ** sum(flags) * F(labels[0], sum(labels))
        for flags in product((0, 1), repeat=len(box))
        for labels in [tuple(box[i][flag] for i, flag in enumerate(flags))]
    )


def contest(left, right, x):
    """Independent child distributions. Enumerate the two possible winners."""
    law = Counter()
    for i, j in product(range(len(x)), repeat=2):
        win = F(1 + x[i] - x[j], 2)
        mass = left[i] * right[j]
        law[i] += win * mass
        law[j] += (1 - win) * mass
    return tuple(law[i] for i in range(len(x)))


def hit_bounds(p, t):
    """Outward interval for the positive root of `h² + (t-1)h = tp`."""
    scale = 2**96
    square = (1 - t) ** 2 + 4 * t * p
    k = isqrt(square * scale**2 // 1)
    return tuple((1 - t + F(j, scale)) / 2 for j in (k, k + 1))


class TestBatch(TestCase):
    def test_every_avoidance_probability(self):
        for low, high in (
            (LOW, HIGH),
            ((0, 1, 5), (7, 1, 9)),
            ((0, 0), (3, 4)),
            ((3, 4), (3, 4)),
            ((0, 7), (0, 8)),
        ):
            active = unknown(low, high)
            self.assertEqual(batch_law(low, high), clock_law(low, high))
            for k in (1, 3):
                law = union(batch_law(low, high), k)
                self.assertEqual(sum(law.values()), 1)
                for flags in product((0, 1), repeat=len(low)):
                    blocked = {i for i in active if flags[i]}
                    a = sum(x for i, x in enumerate(low) if i not in blocked)
                    b = sum(high[i] for i in blocked)
                    avoid = F(a, a + b) ** k if blocked else 1
                    self.assertEqual(
                        sum(p for s, p in law.items() if not s & blocked), avoid
                    )
                lower = sum(
                    1 - (1 - F(high[i], high[i] + sum(low) - low[i])) ** k
                    for i in active
                )
                self.assertEqual(sum(len(s) * p for s, p in law.items()), lower)
                if low == LOW:
                    self.assertEqual(lower, F(74, 65) if k == 1 else F(45398, 21125))

    def test_sparse_teacher(self):
        row = conditional((0, 1, 0, 2), LOW, HIGH, {0: 2, 1: 3})
        self.assertEqual(row, {0: F(5, 8), 1: F(1, 4), 2: F(1, 8)})
        with self.assertRaises(ValueError):
            conditional((2, 3), LOW, HIGH, WEIGHT)
        for payoff in (*product((0, 1), repeat=4), (3, -2, 4, 1)):
            mean, second = moments(LOW, HIGH, WEIGHT, payoff)
            plain = sum(
                F(w, sum(WEIGHT)) * v for w, v in zip(WEIGHT, payoff, strict=True)
            )
            raw = sum(
                F(w, sum(WEIGHT)) * v**2 for w, v in zip(WEIGHT, payoff, strict=True)
            )
            self.assertEqual(mean, plain)
            self.assertLessEqual(mean**2, second)
            self.assertLessEqual(second, raw)
            self.assertEqual(second < raw, len(set(payoff)) > 1)

    def test_overflow_keeps_the_prefix(self):
        def visit(prefix, mass, limit):
            if len(prefix) == limit:
                for j, w in enumerate(WEIGHT):
                    yield (*prefix, j), mass * F(w, sum(WEIGHT))
                return
            for i, low in enumerate(LOW):
                yield (*prefix, i), mass * F(low, sum(HIGH))
                if HIGH[i] > low:
                    tail = mass * F(HIGH[i] - low, sum(HIGH))
                    yield from visit((*prefix, i), tail, limit)

        for limit in (0, 1, 3):
            label = Counter()
            for ticket, mass in visit((), 1, limit):
                for i, share in conditional(ticket, LOW, HIGH, WEIGHT).items():
                    label[i] += mass * share
            for j, w in enumerate(WEIGHT):
                self.assertEqual(label[j], F(w, sum(WEIGHT)))

    def test_batch_capacity(self):
        law = batch_law((1, 1, 1), (1, 2, 2))
        sizes = Counter()
        for group, probability in law.items():
            sizes[len(group)] += probability
        self.assertEqual(sizes, {0: F(1, 5), 1: F(3, 5), 2: F(1, 5)})
        for a, b in product((F(i, 8) for i in range(8, 17)), repeat=2):
            residual = F(0)
            for x in (a, b):
                alone = x / (x + 3)
                self.assertLessEqual(alone, F(5, 12))
                left = x / (1 + a + b) - alone
                self.assertGreaterEqual(left, 0)
                residual += left
            self.assertLessEqual(residual, F(1, 6))
        self.assertGreater(sizes[1] + 10 * sizes[2], F(5, 6) + F(10, 6))

    def test_label_error(self):
        conditioned = plain = F(0)
        for j in range(4):
            basis = tuple(int(i == j) for i in range(4))
            p, second = moments(LOW, HIGH, WEIGHT, basis)
            conditioned += second - p**2
            plain += p - p**2
        self.assertEqual((conditioned, plain), (F(481, 882), F(69, 98)))

    def test_training_control_on_identical_query_sets(self):
        tickets = batch_law((1, 1), (3, 3))
        prior = Counter()
        scores = (1, 2)
        truth, square = moments((1, 1), (3, 3), scores, (0, 1))
        mean = error = F(0)
        for slots in product((0, 1), repeat=2):
            prior[frozenset(slots)] += F(1, 4)
            y = F(2 * sum(slots), sum(scores[i] for i in slots))
            mean += y / 4
            error += (truth - y) ** 2 / 4
        self.assertEqual(tickets, prior)
        both = (truth - prior[frozenset({1})]) / prior[frozenset({0, 1})]
        floor = (1 + 2 * both**2) / 4 - truth**2
        self.assertEqual((truth, both), (F(2, 3), F(5, 6)))
        self.assertEqual((square - truth**2, floor), (F(11, 63), F(11, 72)))
        self.assertEqual((mean - truth, error), (F(-1, 12), F(5, 36)))
        self.assertLess(error, floor)

    def test_all_layers_needed(self):
        for n in range(2, 8):
            self.assertNotEqual(mixed_identity(((3, 4),) + ((1, 2),) * (n - 1)), 0)

    def test_posterior_clocks_need_extra_queries(self):
        clocks = (F(2, 5), 1, 2)
        for scores, winner in (((0, 1, 0), 1), ((0, 1, 1), 0)):
            bounds = reverse_bounds(scores)
            for j in range(3):
                if j != winner:
                    self.assertLess(
                        clocks[winner] / bounds[winner][0], clocks[j] / bounds[j][1]
                    )

    def test_binary_coupling(self):
        for p in (F(1, 3), F(2, 5), F(1, 2), F(2, 3)):
            gap = (p - F(1, 2)) / (p * (1 - p))
            self.assertLessEqual(abs(gap), F(3, 4))
            low, high = reverse_bounds((gap, 0))[0]
            self.assertTrue(low <= p <= high)
            # Each singleton has measure 1/3. On the middle third use both.
            self.assertTrue(0 <= 3 * p - 1 <= 1)

    def test_three_action_density(self):
        for gaps in product((F(1, 10), F(1), F(4)), repeat=3):
            a = tuple(p / gap**2 for p, gap in zip((1, 2, 5), gaps, strict=True))
            b = tuple(v / sum(a) for v in a)
            h = sum(b[i] / gaps[i] for i in range(3))
            f = sum(1 / gap for gap in gaps) - h
            density = {2 * a[i] * b[i - 1] * b[i - 2] * f for i in range(3)}
            self.assertEqual(len(density), 1)
            self.assertGreater(min(density), 0)

    def test_three_action_transform(self):
        # Bound P(X >= a, Y <= X+b) using vertical strips of the first CDF.
        prior = (2, 3, 1)
        a, b = F(-1, 3), F(1, 2)
        target = reverse_bounds((0, -a, -a - b), prior=prior)[1]

        def cdf(x, y):
            return reverse_bounds((0, -x, -y), 48, prior)[0]

        low = high = F(0)
        edges = [a + F(i, 32 - i) for i in range(32)]
        for x, z in pairwise(edges):
            left, right = cdf(x, x + b), cdf(z, x + b)
            above, top = cdf(x, z + b), cdf(z, z + b)
            low += right[0] - left[1]
            high += top[1] - above[0]
            self.assertGreater(top[0] - above[1] - right[1] + left[0], 0)
        marginal = reverse_bounds((0, -edges[-1]), 48, prior[:2], F(5, 6))[0]
        high += 1 - marginal[0]
        self.assertTrue(low < target[0] <= target[1] < high)
        self.assertLess(high - low, F(1, 20))

    def test_common_interval_recursion(self):
        x = (0, F(1, 3), F(2, 3), 1)
        policy = tuple(F(v, 20) for v in (1, 1, 1, 17))
        mean = sum(p * v for p, v in zip(policy, x, strict=True))
        duel = contest(policy, policy, x)
        for t in (F(1, 8), F(1, 2), F(1), F(2)):
            prior = tuple(
                p * (t + mean - v) / t for p, v in zip(policy, x, strict=True)
            )
            self.assertEqual(sum(prior), 1)
            self.assertGreater(min(prior), 0)
            self.assertEqual(
                tuple((t * p + d) / (1 + t) for p, d in zip(prior, duel, strict=True)),
                policy,
            )
            if t < 1:
                finite = reverse_bounds(x, prior=prior, penalty=1 / t)
                for p, bounds in zip(policy, finite, strict=True):
                    self.assertGreater(p, t * bounds[1])
        for x in product((0, 1), repeat=4):
            for i in range(4):
                unit = tuple(int(j == i) for j in range(4))
                if x[i]:
                    for child in (contest(policy, unit, x), contest(unit, policy, x)):
                        self.assertEqual(
                            sum(p * v for p, v in zip(child, x, strict=True)), 1
                        )

    def test_common_interval_cost(self):
        # Compare a direct posterior solve to the survival formula at the corner.
        rows = (
            (F(1, 8), 316892793, 361912731),
            (F(1, 2), 181994535, 339868184),
            (F(1), 19026298, 70312663),
            (F(2), 1989071, 7890947),
        )
        for t, one, four in rows:
            a, b = hit_bounds(F(1, 362), t)
            low, high = reverse_bounds((1, 0), prior=(1, 361), penalty=t)[0]
            self.assertTrue(low <= b and a <= high)
            for end, k in product((a, b), (1, 4)):
                rows_paid = 362 * (1 - (1 - end) ** k)
                self.assertEqual(round(rows_paid * 10**6), one if k == 1 else four)
            if t < 1:
                # Mixing the finite component with a full menu preserves the hit law.
                for p in (F(1, 362), F(1, 3), F(1)):
                    low, high = hit_bounds(p, t)
                    small, large = hit_bounds(p, 1 / t)
                    self.assertLessEqual(low, 1 - t + t * large)
                    self.assertLessEqual(1 - t + t * small, high)
        tail = F(1)
        mean = F(0)
        for n in range(1, 100):
            mean += tail
            tail -= F(comb(2 * n - 2, n - 1), n * 2 ** (2 * n - 1))
            self.assertEqual(mean, 2 * n * tail)
        # The coupon collector mean for a uniform prior.
        coupons = sum(F(362, j) for j in range(1, 363))
        self.assertTrue(F(234222, 100) < coupons < F(234223, 100))

    def test_obstruction(self):
        low, high = contrast_bound(1, 2)
        self.assertTrue(F(-108038, 10**9) < low <= high < F(-108037, 10**9))
        for k in (1, 2, 4, 16, 64):
            self.assertLess(contrast_bound(k, k + 6)[1], 0)
        # Every fixed tape. A skipped coordinate cannot alter the output event.
        for i, j, ll, lh, hl, hh in product((0, 1), repeat=6):
            if not i and (ll != hl or lh != hh):
                continue
            if not j and (ll != lh or hl != hh):
                continue
            self.assertGreaterEqual(ll + hh - hl - lh, -i * hl - j * lh)

    def test_exponential_cost_table(self):
        for beta, shown in (
            (0, (1.00, 3.98, 15.67)),
            (0.5, (2.71, 10.70, 40.94)),
            (1, (7.26, 28.18, 100.23)),
            (2, (47.56, 155.92, 323.98)),
            (4, (322.90, 361.95, 362.00)),
        ):
            ratio = exp(2 * beta)
            p = ratio / (361 + ratio)
            for k, value in zip((1, 4, 16), shown, strict=True):
                self.assertEqual(round(362 * (1 - (1 - p) ** k), 2), value)


if __name__ == "__main__":
    main()
