"""Small rational checks for sharing features, scores, and Bellman iterations."""

import unittest
from fractions import Fraction as F
from itertools import product

from heads import Shape, backup, first_reward, shift, two_updates
from opportunity import distinct, grid, inventory


def output(x, scale, gain):
    """One ReLU and two action values."""
    return gain * max(0, scale * x), F(1, 2)


def direct(v, shared, rate):
    """Differentiate every parameter at both states, holding each label fixed."""
    a, b = [v / 2, -v / 2], [1, 1]
    w, bias = [1, -1], 0

    def hidden(x):
        return [max(0, a[i] * x + b[i]) for i in (0, 1)]

    old = {s: hidden(s) for s in (-1, 1)}
    for _ in range(2):
        da, db, dw, dy = [0, 0], [0, 0], [0, 0], 0
        for x in (-1, 1):
            state = hidden(x)
            target = hidden(-x) if shared else old[-x]
            value = sum(w[i] * state[i] for i in (0, 1)) + bias
            error = value - F(4, 5) * (target[0] - target[1])
            # Mean Huber loss over the two observations.
            derivative = min(1, max(-1, error)) * F(1, 2)
            dy += derivative
            for i in (0, 1):
                dw[i] += state[i] * derivative
                if state[i] > 0:
                    da[i] += w[i] * derivative * x
                    db[i] += w[i] * derivative
        for i in (0, 1):
            a[i] -= rate * da[i]
            b[i] -= rate * db[i]
            w[i] -= rate * dw[i]
        bias -= rate * dy
    return a, b, w, bias


class Heads(unittest.TestCase):
    def test_rescaling_preserves_the_function_and_flips_the_backup(self):
        scale = F(1, 4)
        for x in (-3, 0, F(1, 2), 1, 7):
            self.assertEqual(output(x, 1, 1), output(x, scale, 1 / scale))
        frozen = output(1, 1, 1)
        online = output(1, scale, 1 / scale)
        shared = output(1, scale, 1)
        for selector in (None, online):
            self.assertGreater(backup(frozen, [0, 1], selector), F(3, 4))
            self.assertLess(backup(shared, [0, 1], selector), F(3, 4))

    def test_equal_feature_norms_do_not_protect_the_head(self):
        # Swapping two ReLU units leaves their incoming norms equal.
        for x in (-1, 1):
            old = (max(0, x), max(0, -x))
            now = old[::-1]
            value = old[0] - old[1]
            self.assertEqual(value, now[1] - now[0])
            self.assertEqual(-value, now[0] - now[1])

    def test_local_direction(self):
        for sign, shared, rate in product((-1, 1), (False, True), (F(1, 4), F(3, 4))):
            start = F(sign, 1024)
            v, gain = two_updates(start, shared, rate)
            self.assertEqual(
                direct(start, shared, rate),
                ([v / 2, -v / 2], [1, 1], [gain, -gain], 0),
            )
            slope = F(289 if rate > F(1, 2) else 1, 100) if shared else F(-35, 100)
            self.assertLess(abs(v / start - slope), F(1, 100000))
            self.assertEqual(abs(gain * v) > abs(start), shared and rate > F(1, 2))

    def test_shift_and_propagation(self):
        self.assertEqual(shift((3, 2, 7, 9)), (2, 7, 9, 9))
        for duration, k, period in product(range(1, 12), range(1, 8), (1, 2, 5, 14)):
            first, count = first_reward(duration, k, period)
            self.assertEqual(first, max(duration, (duration - k) * period + 1))
            # The number of successful online heads after the shift may exceed one.
            depth = duration - first // period
            self.assertEqual(count, min(k, k - max(1, depth) + 1))
        self.assertEqual(first_reward(5, 3, 14), (29, 1))
        # Five immediate updates on the same chain also reach the root.
        rewards = (1, 0, 0, 0, 0)
        values = (0,) * len(rewards)
        for _ in range(5):
            values = tuple(
                a + b for a, b in zip(rewards, (0, *values[:-1]), strict=True)
            )
        self.assertEqual(values[-1], sum(rewards))
        self.assertEqual(first_reward(5, 5, 14)[0], 5)

    def test_shared_rank_and_decisions(self):
        for k in (1, 2, 3, 9):
            column = (0,) * (k + 1)
            columns = []
            for _ in range(k):
                column = (1, *column[:-1])
                columns.append(column)
            rows = list(zip(*columns, strict=True))
            self.assertEqual(rows[-1], (0,) * k)
            for i in range(k):
                diff = tuple(x - y for x, y in zip(rows[i], rows[i + 1], strict=True))
                self.assertEqual(diff, tuple(int(j == i) for j in range(k)))
            for d, row in enumerate(rows, 1):
                for j, value in enumerate(row, 1):
                    self.assertEqual(j + 1 - d > F(1, 2), value > F(1, 2))

    def test_reuse_with_repeated_rows_masks_and_ties(self):
        # All candidate successors occur in each batch of current states.
        def scores(t, x):
            return (x - t, t - x, t % 3)

        for t in range(10):
            current = {x: scores(t, x) for x in range(8)}
            if t % 3 == 0:
                held = {x: current[x] for x in (0, 1, 2)}
            for x, menu, double in product(
                (2, 1, 2, 0), ((1,), (1, 0), (0, 1), (2, 0, 1)), (False, True)
            ):
                selection = current[x] if double else None
                actual = backup(held[x], menu, selection)
                old = scores(t - t % 3, x)
                direct_scores = scores(t, x) if double else old
                chosen = max(menu, key=direct_scores.__getitem__)
                self.assertEqual(actual, old[chosen])
            with self.assertRaises(KeyError):
                backup(held[3], (0, 1))
        self.assertEqual(backup((0, 2), (1, 0), (1, 1)), 2)
        self.assertEqual(backup((0, 2), (0, 1), (1, 1)), 0)

    def test_static_profiles(self):
        for task, rows, live, requests in (
            (grid("Cliff"), 148, 147, 588),
            (grid("Lake"), 44, 34, 136),
            (inventory(), 55, 55, F(1025, 4)),
        ):
            self.assertEqual(
                (task.rows, task.live, task.requests), (rows, live, requests)
            )
            ref, frozen = task.work()
            owned, full = task.indexed(1)
            self.assertEqual(owned + full, task.indexed(7)[0] + 7 * task.indexed(7)[1])
            self.assertLess(owned + full, ref)
            self.assertGreater(frozen, full)
            self.assertLess(full / (full + 28 * owned), F(1, 100))
        for n in (1, 2, 5):
            keys = [len(set(seq)) for seq in product(range(n), repeat=4)]
            self.assertAlmostEqual(distinct(n, 4), sum(keys) / len(keys))

    def test_budget(self):
        s = Shape()
        self.assertEqual((s.trunk, s.head, s.total), (128, 99, 227))
        self.assertEqual([s.slots(k, False) for k in (1, 2, 9)], [780, 1077, 3156])
        self.assertEqual([s.slots(k, True) for k in (1, 2, 9)], [978, 1275, 3354])
        self.assertEqual(s.current(), 14400)
        self.assertEqual(s.next(), 3840)
        self.assertLess(s.states * s.actions, s.head)
        for shape, k in product((s, Shape(256, 64, 3)), (1, 2, 9)):
            for packed in (True, False):
                self.assertEqual(
                    shape.slots(k, packed) < 4 * shape.total,
                    (3 * k - (1 if packed else 3)) * shape.head < shape.trunk,
                )


if __name__ == "__main__":
    unittest.main()
