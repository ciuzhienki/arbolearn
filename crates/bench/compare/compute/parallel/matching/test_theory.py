"""Exact examples for conditioning on the action counts in a two-action tree."""

import unittest
from fractions import Fraction as F
from functools import partial
from itertools import permutations, product
from math import prod

from theory import (
    Record,
    all_scores,
    balance,
    direct,
    paired,
    permuted,
    raw_bounds,
)

P, Q = F(3, 5), F(2, 5)
MID = F(1, 2)
COST = F(17, 100)
METHODS = all_scores, paired, direct
MIDPOINT = partial(balance, center=MID)
ROW = partial(balance, normalize=True)


def weights(one, bit):
    return one if bit else 1 - one


def observations(bits, first=P, second=Q):
    """The first half belongs to A. Only Direct keeps these labels."""
    return tuple(
        Record(weights(first, z), weights(second, z), F(z), F(z)) for z in bits
    )


def draws(m, first=P, second=Q):
    for bits in product((0, 1), repeat=2 * m):
        rows = observations(bits, first, second)
        mass = prod(r.a for r in rows[:m]) * prod(r.b for r in rows[m:])
        yield rows, mass


def gap(scores):
    a, b = scores
    return a - b


def correct(method, m, cost):
    return sum(
        mass for rows, mass in draws(m) if (gap(method(rows)) > cost) == (P - Q > cost)
    )


def shared_draws(m):
    law = (((1, 1), Q), ((1, 0), P - Q), ((0, 0), 1 - P))
    for events in product(law, repeat=m):
        a, b = zip(*(record for record, _ in events), strict=True)
        yield observations(a + b), prod(mass for _, mass in events)


def root_rows(outcomes, children, end):
    return tuple(
        Record(r.a, r.b, bounds[end], bounds[end])
        for r, bounds in zip(outcomes, children, strict=True)
    )


def improve(scores, penalty):
    if penalty is None:
        value = sum(scores) / 2
        return value, value
    return raw_bounds(scores, penalty)


def root_bound(method, outcomes, children, penalty):
    """Both the exact expectation and the improvement preserve order."""
    return tuple(
        improve(method(root_rows(outcomes, children, end)), penalty)[end]
        for end in (0, 1)
    )


def exact_tree(penalty):
    children = [
        improve((Q - COST, P), penalty),
        improve((P - COST, Q), penalty),
    ]
    bounds = []
    for end in (0, 1):
        zero, one = (child[end] for child in children)
        scores = (Q * zero + P * one, P * zero + Q * one)
        bounds.append(improve(scores, penalty)[end])
    return tuple(bounds)


def two_steps(method, penalty):
    """Enumerate ordered trees. Reuse arithmetic on equal public outcomes."""
    children = {0: [], 1: []}
    for z, (first, second) in enumerate(((Q, P), (P, Q))):
        for rows, prob in draws(2, first, second):
            a, b = method(rows)
            children[z].append((improve((a - COST, b), penalty), prob))

    count, total = 0, F(0)
    mean = [F(0), F(0)]
    for outcomes, prob in draws(1):
        table = {}
        for left, right in product(*(children[r.x] for r in outcomes)):
            mass = prob * left[1] * right[1]
            key = left[0], right[0]
            table[key] = table.get(key, 0) + mass
            count += 1
            total += mass
        for key, mass in table.items():
            low, high = root_bound(method, outcomes, key, penalty)
            mean[0] += mass * low
            mean[1] += mass * high
    return count, total, tuple(mean)


def tagged_orders(rows):
    """List the three partitions of four tags and their four orientations."""
    for i, j, k, h in permutations(range(4)):
        if i and k:
            continue  # Put tag zero in the first pair to omit a common factor.
        mass = rows[i].a * rows[j].a * rows[k].b * rows[h].b
        yield i + k, (i, j, k, h), mass


def tagged_value(method, tree, orders, *, root_method=None):
    """Bit zero ends the tree. At bit one improve a fresh child estimate."""
    root, left, right = (
        tuple(node[i] for i in order) for node, order in zip(tree, orders, strict=True)
    )
    child = []
    for rows in (left, right):
        a, b = method(rows)
        child.append(max(a - COST, b))
    # Keep the child attached to its tag when the root records move.
    values = (*child, 0, 0)
    returns = tuple(
        r._replace(x=F(1, 8) + MID * values[i], y=values[i])
        for r, i in zip(root, orders[0], strict=True)
    )
    return max((root_method or method)(returns))


class TestMatching(unittest.TestCase):
    def test_every_slot_permutation(self):
        unusual = (
            Record(0, 3, 11, -4),
            Record(2, 0, -7, 8),
            Record(7, 3, 7, F(2, 7)),
            Record(1, 1, 0, 4),
        )
        for rows in (
            observations((1, 0)),
            observations((0, 1, 1, 0)),
            observations((1, 0, 1, 1, 1, 0)),
            unusual,
            unusual + unusual[2:],
        ):
            result = permuted(rows)
            self.assertEqual(all_scores(rows), result)
            for order in set(permutations(rows)):
                self.assertEqual(all_scores(order), result)

    def test_pair_oracle(self):
        rows = observations((1, 0, 0, 1))
        slots = []
        for partition, order, mass in tagged_orders(rows):
            if partition == 2:
                sample = tuple(rows[i] for i in order)
                self.assertEqual(paired(sample), paired(rows))
                slots.append((direct(sample), mass))
        self.assertEqual(len(slots), 4)
        total = sum(p for _, p in slots)
        for index in (0, 1):
            self.assertEqual(
                sum(p * scores[index] for scores, p in slots),
                total * paired(rows)[index],
            )

    def test_row_and_column_mass(self):
        rows = observations((1, 0, 1, 1))
        scale = F(1, 10**400)
        changed = (rows[0]._replace(a=P * scale, b=Q * scale), *rows[1:])
        for method in METHODS:
            self.assertEqual(method(rows), method(changed))
            a, b = method(rows)
            shifted = tuple(r._replace(x=r.x - 17) for r in rows)
            self.assertEqual(method(shifted), (a - 17, b))
            for i in range(4):
                indicator = tuple(
                    r._replace(x=int(j == i), y=int(j == i)) for j, r in enumerate(rows)
                )
                self.assertEqual(sum(method(indicator)), MID)

    def test_structural_zeros(self):
        only_a, only_b = Record(1, 0, 2, 4), Record(0, 1, -1, 5)
        self.assertEqual(all_scores((only_a, only_b)), (2, 5))
        for method in (permuted, all_scores, paired, balance, direct):
            for rows in (
                (),
                (only_b,),
                (only_b, only_b),
                (Record(-1, 1, 3, 2), only_a),
                (Record(0, 0, 2, 4), only_b),
            ):
                with self.assertRaises(ValueError):
                    method(rows)
        rows = only_a, only_b, only_a, only_b
        self.assertEqual(all_scores(rows), (2, 5))
        with self.assertRaisesRegex(ValueError, "in pair"):
            paired(rows)
        with self.assertRaisesRegex(ValueError, "observed assignment"):
            direct((only_b, only_a))
        for row in (only_a, only_b):
            with self.assertRaisesRegex(ValueError, "empty row"):
                ROW((row, row))
            with self.assertRaisesRegex(ValueError, "possible assignment"):
                balance((row, row, row, Record(1, 1, 0, 0)))

    def test_counts_and_margins(self):
        for k, margin in enumerate((0, F(5, 26), F(65, 241), F(5, 26), 0)):
            rows = observations((1,) * k + (0,) * (4 - k))
            scores = all_scores(rows)
            self.assertEqual(gap(scores), margin)
            self.assertEqual(sum(scores), F(k, 2))
            self.assertEqual(gap(balance(rows, center=MID)), P - Q)

    def test_probability_of_the_better_action(self):
        expected = (
            (all_scores, 8848, 4800),
            (paired, 7696, 4800),
            (direct, 4752, 6400),
            (balance, 6928, 7600),
            (ROW, 3856, 10000),
            (MIDPOINT, 10000, 10000),
        )
        for method, good, bad in expected:
            self.assertEqual(correct(method, 2, COST), F(good, 10000))
            self.assertEqual(correct(method, 1, F(3, 10)), F(bad, 10000))

    def test_equal_mean_and_linear_variance(self):
        methods = (*METHODS, balance)
        for m in (1, 2):
            variances = []
            for method in methods:
                scores = [(method(rows), prob) for rows, prob in draws(m)]
                for index, truth in enumerate((P, Q)):
                    self.assertEqual(sum(s[index] * p for s, p in scores), truth)
                variances.append(sum(p * (gap(s) - P + Q) ** 2 for s, p in scores))
            whole, pair, path, mixture = variances
            self.assertLessEqual(whole, pair)
            self.assertLess(pair, path)
            self.assertEqual(mixture, F(12, 625 * m))
            self.assertEqual(whole, (F(12, 325), F(102, 15665))[m - 1])
            self.assertEqual(mixture < whole, m == 1)

    def test_center_from_the_same_records(self):
        mean = F(0)
        for rows, mass in draws(1):
            center = (rows[0].x + rows[1].x) / 2
            mean += mass * gap(balance(rows, center=center))
        self.assertEqual(mean, F(13, 125))
        self.assertLess(mean, P - Q)

    def test_lower_bias_can_raise_squared_error(self):
        truth = F(9, 10)
        for method, mean, mse in (
            (direct, F(99, 100), F(9, 500)),
            (all_scores, truth, F(9, 200)),
            (paired, truth, F(9, 200)),
        ):
            law = [(max(method(r)), p) for r, p in draws(1, truth, truth)]
            self.assertEqual(sum(p * value for value, p in law), mean)
            self.assertEqual(sum(p * (value - truth) ** 2 for value, p in law), mse)
            # A fixed parent policy with coefficient -1 reverses the lower bound.
            if method is direct:
                self.assertLess(sum(-p * v for v, p in law), -truth)

    def test_wrong_density(self):
        mean = F(0)
        for rows, mass in draws(1):
            a, b = all_scores(tuple(r._replace(a=MID, b=MID) for r in rows))
            self.assertEqual(a, b)
            mean += mass * max(a, b)
        self.assertEqual(mean, MID)
        self.assertLess(mean, P)

    def test_common_noise_invalidates_the_swap_odds(self):
        law = list(shared_draws(1))
        self.assertEqual(sum(p * gap(direct(r)) for r, p in law), P - Q)
        self.assertEqual(sum(p * gap(all_scores(r)) for r, p in law), F(1, 13))
        two = [(gap(all_scores(r)), p) for r, p in shared_draws(2)]
        self.assertEqual(sum(p * g for g, p in two), F(497, 3133))
        self.assertEqual(sum(p for g, p in two if g > COST), F(17, 25))
        for m, cost, success in ((1, F(3, 10), F(4, 5)), (2, COST, F(9, 25))):
            rate = sum(
                p
                for r, p in shared_draws(m)
                if (gap(direct(r)) > cost) == (P - Q > cost)
            )
            self.assertEqual(rate, success)

    def test_square_root_enclosure(self):
        self.assertEqual(raw_bounds((F(3), F(0)), 4), (2, 2))
        lower, upper = raw_bounds((F(1), F(0)), 1)
        self.assertLess(4 * lower**2, 2)
        self.assertGreater(4 * upper**2, 2)
        self.assertLessEqual(upper - lower, F(1, 2**32))
        for penalty in (-1, 0.5):
            with self.assertRaises(ValueError):
                raw_bounds((1, 0), penalty)

    def test_two_decisions(self):
        self.assertEqual(exact_tree(0), (F(133, 250),) * 2)
        digits = {
            0: (53200000, 55614893, 56554279, 80486640, 54646973, 59720981, 52172000),
            MID: (44580134, 45283681, 45721130, 57956721, 44827857, 45937615, 44151660),
            None: (41500000,) * 7,
        }
        for penalty, expected in digits.items():
            values = [exact_tree(penalty)]
            for method in (*METHODS, MIDPOINT, balance, ROW):
                count, total, bounds = two_steps(method, penalty)
                self.assertEqual((count, total), (1024, 1))
                if penalty is None:
                    self.assertEqual(values[-1], bounds)
                elif method in METHODS:
                    self.assertLess(values[-1][1], bounds[0])
                values.append(bounds)
            if penalty is not None:
                exact, whole, _, _, center, mixture, ratio = values
                for left, right in (
                    (ratio, exact),
                    (exact, center),
                    (center, whole),
                    (whole, mixture),
                ):
                    self.assertLess(left[1], right[0])
            for endpoints, shown in zip(values, expected, strict=True):
                for end in endpoints:
                    self.assertEqual(end * 10**8 // 1, shown)

    def test_conditional_order_at_both_levels(self):
        # Fix the tagged All evidence, then reveal a partition at each node.
        tree = tuple(map(observations, ((1, 1, 0, 0), (1, 0, 1, 0), (1, 1, 1, 0))))
        groups = {}
        roots = {}
        for refinement in product(*(tagged_orders(rows) for rows in tree)):
            key, orders, factors = zip(*refinement, strict=True)
            mass = prod(factors)
            coarse = tagged_value(paired, tree, orders)
            fine = tagged_value(direct, tree, orders)
            value, weight, total = groups.get(key, (coarse, 0, 0))
            self.assertEqual(value, coarse)
            groups[key] = value, weight + mass, total + mass * fine
            # Reveal only the root partition to isolate the effect at that level.
            local = tagged_value(all_scores, tree, orders, root_method=paired)
            value, weight, total = roots.get(key[0], (local, 0, 0))
            self.assertEqual(value, local)
            roots[key[0]] = value, weight + mass, total + mass * coarse
        self.assertEqual(len(groups), 27)
        self.assertEqual(len(roots), 3)
        for value, weight, total in (*groups.values(), *roots.values()):
            self.assertLessEqual(weight * value, total)
        whole = tagged_value(all_scores, tree, (range(4),) * 3)
        self.assertLess(sum(w * (whole - v) for v, w, _ in roots.values()), 0)


if __name__ == "__main__":
    unittest.main()
