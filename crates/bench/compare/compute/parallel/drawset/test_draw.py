"""Finite checks for the integer sampler. All inputs are synthetic."""

import math
import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random

from draw import evaluate, plan, teacher_exact

LOW = (1, 2, 3, 5)
HIGH = (3, 4, 3, 9)
WEIGHT = (2, 3, 3, 6)


class Tape:
    """Predetermined integer draws, including interval-boundary cases."""

    def __init__(self, values):
        self.values = iter(values)
        self.stops = []

    def randrange(self, stop):
        value = next(self.values)
        if not 0 <= value < stop:
            raise AssertionError((value, stop))
        self.stops.append(stop)
        return value


class Recording:
    def __init__(self, seed):
        self.generator = Random(seed)
        self.raw = []

    def randrange(self, stop):
        z = self.generator.randrange(stop)
        self.raw.append(z)
        return z


class Answers:
    """Only reads of paid coordinates are valid, even for a dense source."""

    def __init__(self, values, allowed):
        self.values = values
        self.allowed = set(allowed)
        self.reads = []

    def __getitem__(self, i):
        if i not in self.allowed or i in self.reads:
            raise AssertionError(f"unexpected read of {i}")
        self.reads.append(i)
        return self.values[i]

    def __iter__(self):
        raise AssertionError("attempted a dense scan")


def serial(lo, hi, weights, raw):
    """Ordinary rejection on independent tapes, one tape per requested draw.

    Walk the upper intervals linearly. Stop paying at the first true win.
    Ignore the rest of that tape through the first guaranteed win, which locates the next independent list in the flattened recording. Return the within-band heights so evaluation can share the exact same coins.
    """
    heights, lists, winners = [], [], []
    paid = set()
    row = []
    won = False
    for value in raw:
        for i, upper in enumerate(hi):
            if value < upper:
                break
            value -= upper
        else:
            raise AssertionError("proposal outside the upper intervals")
        row.append(i)
        if not won:
            if hi[i] != lo[i]:
                paid.add(i)
            if value >= lo[i]:
                heights.append(value - lo[i])
            if value < weights[i]:
                winners.append(i)
                won = True
        if value < lo[i]:
            if not won:
                raise AssertionError("a guaranteed win was rejected")
            lists.append(tuple(row))
            row = []
            won = False
    if row:
        raise AssertionError("incomplete recorded list")
    return tuple(lists), tuple(winners), paid, heights


class DrawTests(unittest.TestCase):
    def test_invalid_input_before_any_randomness(self):
        for lo, hi, k in (
            ([], [], 1),
            ([0], [1], 1),
            ([1], [], 1),
            ([1], [0], 1),
            ([1, -1], [1, 3], 1),
            ([1.0], [1], 1),
            ([1], [1.0], 1),
            ([True], [2], 1),
            ([1], [True], 1),
            ([1], [2], 0),
            ([1], [2], -1),
            ([1], [2], 1.5),
            ([1], [2], True),
        ):
            with self.subTest(lo=lo, hi=hi, k=k), self.assertRaises(ValueError):
                plan(lo, hi, k, Tape([]))

    def test_known_zero_and_fixed_weights(self):
        lo = [0, 2, 0, 3, 0]
        p = plan(lo, lo, 4, Tape([0, 1, 2, 4]))
        lo[1] = 91
        self.assertEqual(p.lo, (0, 2, 0, 3, 0))
        self.assertEqual(p.needs, ())
        self.assertEqual(p.lists, ((1,), (1,), (3,), (3,)))
        out = evaluate(p, Answers({}, ()), Tape([]))
        self.assertEqual(out.winners, (1, 1, 3, 3))
        self.assertEqual(out.weights, (2, 2, 3, 3))
        self.assertEqual(out.teacher, {1: 0.5, 3: 0.5})
        self.assertEqual(out.tickets, p.k)

    def test_fixed_weights_can_hide_model_scores(self):
        # Quantization, or ignoring the score entirely, can fix the integer weight even though the caller must still retrieve the winner's score.
        fixed = (0, 1, 1, 2)
        for mask in ((True,), (True, False, False, 1), (False,) * 5):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                plan(fixed, fixed, 3, Tape([]), hidden_scores=mask)
        p = plan(
            fixed,
            fixed,
            3,
            Tape([1, 1, 2]),
            hidden_scores=iter((True, True, True, False)),
        )
        self.assertEqual(p.needs, (2,))
        self.assertEqual(p.lists, ((2,), (2,), (3,)))
        with self.assertRaises(KeyError):
            evaluate(p, {}, Tape([]))
        with self.assertRaises(ValueError):
            evaluate(p, {2: 2}, Tape([]))
        oracle = Answers(fixed, p.needs)
        out = evaluate(p, oracle, Tape([]))
        self.assertEqual(oracle.reads, [2])
        self.assertEqual((out.winners, out.weights), ((2, 2, 3), (1, 1, 2)))
        self.assertEqual(teacher_exact(p, {2: 1}), {2: F(2, 3), 3: F(1, 3)})

    def test_hidden_scores_preserve_dense_and_sparse_equivalence(self):
        # The mask adds the fixed final label and cannot suppress a prefix.
        p = plan(
            LOW, HIGH, 2, Tape([1, 7, 5, 7]), hidden_scores=(False, False, True, True)
        )
        self.assertEqual(p.needs, (0, 1, 2))
        sparse = {i: WEIGHT[i] for i in p.needs}
        dense = dict(enumerate(WEIGHT))
        for heights in product(range(2), repeat=2):
            left = evaluate(p, sparse, Tape(heights))
            right = evaluate(p, dense, Tape(heights))
            self.assertEqual(left, right)
            self.assertEqual(left.weights, tuple(WEIGHT[i] for i in left.winners))
        self.assertEqual(teacher_exact(p, sparse), teacher_exact(p, dense))

    def test_guaranteed_unknown_still_needs_the_score(self):
        p = plan([0, 2], [0, 4], 2, Tape([0, 1]))
        self.assertEqual(p.needs, (1,))
        self.assertEqual(evaluate(plan=p, scores={1: 3}, rng=Tape([])).weights, (3, 3))
        with self.assertRaises(KeyError):
            evaluate(p, {}, Tape([]))
        for bad in [0, 1, 5, 2.0, True, None]:
            with self.subTest(weight=bad), self.assertRaises(ValueError):
                evaluate(p, {1: bad}, Tape([]))

    def test_repeated_tickets_and_cached_coordinates(self):
        p = plan(LOW, HIGH, 1, Tape([1, 5, 2, 7]))
        self.assertEqual(p.lists, ((0, 1, 0, 2),))
        self.assertEqual(p.needs, (0, 1))
        oracle = Answers(WEIGHT, p.needs)
        out = evaluate(p, oracle, Tape([0]))
        self.assertEqual(oracle.reads, [0, 1])
        self.assertEqual((out.winners, out.weights, out.tickets), ((0,), (2,), 4))
        exact = teacher_exact(p, {0: 2, 1: 3})
        self.assertEqual(exact, {0: F(5, 8), 1: F(1, 4), 2: F(1, 8)})
        self.assertEqual(out.teacher, exact)
        replay = evaluate(p, {0: 2, 1: 3, 2: None, 3: None}, Tape([1, 1, 1]))
        self.assertEqual((replay.winners, replay.weights), ((2,), (3,)))
        self.assertEqual(replay.teacher, out.teacher)
        changed = evaluate(p, dict(enumerate(HIGH)), Tape([1]))
        self.assertEqual((changed.weights, changed.teacher), ((3,), {0: 1.0}))
        # A missing, invalid, or late answer must fail before the first height draw.
        with self.assertRaises(ValueError):
            evaluate(p, {0: 2, 1: -1}, Tape([]))

    def test_exact_one_ticket_recurrence(self):
        # Label 2 is known and receives a lower ticket at z=7. Appending it forces every upper-only first ticket to terminate in this check.
        u = sum(HIGH)
        first = []
        for z in range(u):
            p = plan(LOW, HIGH, 1, Tape([z, 7]))
            first.append(p)
        for weights in product(
            *(range(a, b + 1) for a, b in zip(LOW, HIGH, strict=True))
        ):
            accepted = Counter()
            for p in first:
                row = p.lists[0]
                i = row[0]
                self.assertEqual(p.needs, (i,) if i != 2 else ())
                answers = dict(enumerate(weights))
                if len(row) == 1:
                    actual = evaluate(p, answers, Tape([]))
                    self.assertEqual(actual.winners, (i,))
                    accepted[i] += F(1, u)
                else:
                    width = HIGH[i] - LOW[i]
                    for height in range(width):
                        actual = evaluate(p, answers, Tape([height]))
                        (selected,) = actual.winners
                        if selected == i:
                            accepted[i] += F(1, u * width)
                        else:
                            self.assertEqual(selected, 2)
            # A rejection renews the same independent experiment.
            success = sum(accepted.values())
            self.assertEqual(success, F(sum(weights), u))
            for i, w in enumerate(weights):
                self.assertEqual(accepted[i] / success, F(w, sum(weights)))

    def test_exact_group_avoidance_and_expected_paid_rows(self):
        single = [plan(LOW, HIGH, 1, Tape([z, 7])) for z in range(sum(HIGH))]
        for k in [1, 3]:
            expected = F(0)
            for flags in product([False, True], repeat=3):
                group = {i for i, yes in zip([0, 1, 3], flags, strict=True) if yes}
                hit = sum(not group.isdisjoint(p.needs) for p in single)
                safe = sum(
                    len(p.lists[0]) == 1 and group.isdisjoint(p.needs) for p in single
                )
                avoid = F(safe, safe + hit) ** k
                a = sum(x for i, x in enumerate(LOW) if i not in group)
                b = sum(HIGH[i] for i in group)
                self.assertEqual(avoid, F(a, a + b) ** k)
                if len(group) == 1:
                    expected += 1 - avoid
            self.assertEqual(expected, F(74, 65) if k == 1 else F(45398, 21125))

    def test_joint_law_given_two_lists(self):
        # The two lists share queried scores but not acceptance coins.
        p = plan(LOW, HIGH, 2, Tape([1, 5, 1, 7, 5, 7]))
        self.assertEqual(p.lists, ((0, 1, 0, 2), (1, 2)))
        scores = dict(enumerate(WEIGHT))
        first = {0: F(5, 8), 1: F(1, 4), 2: F(1, 8)}
        second = {1: F(1, 2), 2: F(1, 2)}
        exact = teacher_exact(plan=p, scores=scores)
        self.assertEqual(
            exact, {i: (v + second.get(i, 0)) / 2 for i, v in first.items()}
        )
        observed = Counter()
        for heights in product(range(2), repeat=4):
            out = evaluate(p, scores, Tape(heights))
            self.assertEqual(out.teacher, exact)
            observed[out.winners] += F(1, 16)
        self.assertEqual(
            observed,
            {(i, j): x * y for i, x in first.items() for j, y in second.items()},
        )

    def test_serial_coupling(self):
        for size in (1, 6, 362):
            lo = tuple(1 + i % 5 for i in range(size))
            hi = tuple(
                a if i % 7 == 4 else (739 * a + 50) // 100 for i, a in enumerate(lo)
            )
            for seed in range(20):
                rng = Recording(seed)
                p = plan(lo, hi, 4, rng)
                for w in (
                    lo,
                    hi,
                    tuple((x + y) // 2 for x, y in zip(lo, hi, strict=True)),
                ):
                    lists, winners, paid, heights = serial(lo, hi, w, rng.raw)
                    self.assertEqual(p.lists, lists)
                    self.assertTrue(paid.issubset(p.needs))
                    self.assertEqual(
                        p.needs,
                        tuple(
                            sorted({i for row in lists for i in row if lo[i] < hi[i]})
                        ),
                    )
                    tape = Tape(heights)
                    out = evaluate(p, Answers(w, p.needs), tape)
                    self.assertEqual(len(tape.stops), len(heights))
                    self.assertEqual(out.winners, winners)
                    self.assertEqual(out.weights, tuple(w[i] for i in winners))
                    self.assertEqual(out.tickets, len(rng.raw))
                    reference = teacher_exact(p, dict(enumerate(w)))
                    self.assertEqual(sum(reference.values()), 1)
                    self.assertAlmostEqual(math.fsum(out.teacher.values()), 1)
                    self.assertEqual(out.teacher.keys(), reference.keys())
                    for i, mass in reference.items():
                        self.assertAlmostEqual(out.teacher[i], float(mass))

    def test_long_serial_coupling_with_zero_bounds(self):
        lo, hi = (0, 0, 2, 0, 0), (0, 3, 3, 2, 0)
        w = (0, 2, 2, 1, 0)
        raw = [2, 7, 5] * 400 + [3, 6, 3]
        p = plan(lo, hi, 2, Tape(raw))
        lists, winners, paid, heights = serial(lo, hi, w, raw)
        self.assertEqual((p.lists, p.needs), (lists, (1, 2, 3)))
        self.assertEqual(paid, set(p.needs))
        out = evaluate(p, Answers(w, p.needs), Tape(heights))
        self.assertEqual(winners, (2, 3))
        self.assertEqual(out.winners, winners)
        self.assertEqual(out.weights, (2, 1))
        self.assertEqual(out.tickets, len(raw))

    def test_ratios_with_integers_beyond_binary64_range(self):
        for width in (1 << 1024, 1 << 4096):
            p = plan((0, width), (width, width), 1, Tape([0, width]))
            for weight in (1, width // 2, width - 1):
                out = evaluate(p, {0: weight}, Tape([weight - 1]))
                self.assertEqual((out.winners, out.weights), ((0,), (weight,)))
                exact = teacher_exact(p, {0: weight})
                self.assertEqual(exact[0], F(weight, width))
                for i, expected in exact.items():
                    self.assertEqual(out.teacher.get(i, 0.0), float(expected))

    def test_averaging_can_underflow_after_an_actual_win(self):
        width = 1 << 1074
        p = plan((0, width), (width, width), 2, Tape([0, width, width]))
        self.assertGreater(1 / width, 0)
        out = evaluate(p, {0: 1}, Tape([0]))
        self.assertEqual((out.winners, out.weights), ((0, 1), (1, width)))
        self.assertEqual(teacher_exact(p, {0: 1})[0], F(1, 2 * width))
        self.assertNotIn(0, out.teacher)

    def test_huge_integer_boundary_and_zero_lower_coordinate(self):
        width = 1 << 60
        p = plan([0, width], [width, width], 1, Tape([0, width]))
        scores = {0: width - 1}
        self.assertEqual((width - 1) / width, 1.0)
        out = evaluate(p, scores, Tape([width - 1]))
        self.assertEqual(out.winners, (1,))
        self.assertEqual(out.weights, (width,))
        self.assertEqual(out.teacher[1], 1 / width)
        self.assertEqual(teacher_exact(p, scores)[1], F(1, width))

    def test_no_prefix_cutoff_after_binary64_underflow(self):
        count = 1080
        p = plan((0, 2), (2, 2), 1, Tape([0] * count + [2]))
        out = evaluate(p, {0: 1}, Tape([1] * count))
        self.assertEqual((out.winners, out.weights), ((1,), (2,)))
        self.assertEqual(out.tickets, count + 1)
        self.assertEqual(teacher_exact(p, {0: 1})[1], F(1, 2**count))
        self.assertNotIn(1, out.teacher)


if __name__ == "__main__":
    unittest.main()
