"""Check the maps, exact hard solutions, and constants in the soft bounds."""

import unittest
from fractions import Fraction as F
from itertools import accumulate, product
from math import prod

from hard import HORIZONS, TRANSITIONS, backward, check, immediate, model, switch_shift
from scan import Clip, envelope, scan


class TestClamp(unittest.TestCase):
    def test_composition(self):
        maps = (
            Clip(0, F(3, 7)),
            Clip(1, 0),
            Clip(-1, 1),
            Clip(F(1, 3), F(-2, 3), 0, None),
            Clip(F(-1, 2), 1, -2, None),
            Clip(-2, 1, None, 4),
            Clip(1, 0, -1, 1),
            Clip(-1, -4, -8, -2),
        )
        for f, g in product(maps, repeat=2):
            fg = f.after(g)
            for x in (F(-100), F(-1), F(0), F(3, 2), F(100)):
                self.assertEqual(fg(x), f(g(x)))
            for h in maps:
                self.assertEqual(fg.after(h), f.after(g.after(h)))
        values, work = scan(maps, F(-7))
        for i, f in enumerate(maps):
            self.assertEqual(values[i], f(values[i + 1]))
        self.assertEqual(work, (6, 8))
        with self.assertRaises(ValueError):
            scan(maps[:3], F(0))

    def test_common_slopes_and_duplicate_actions(self):
        lo, hi = F(1, 4), F(3, 4)
        menus = (
            ((lo, 1),),
            ((hi, -1),),
            ((hi, 0), (lo, 1)),
            ((lo, 1), (hi, 4), (lo, 2)),
            ((hi, 1), (lo, 2), (lo, 0)),
        )
        for rows in product(menus, repeat=2):
            step = envelope(rows)
            for i in range(-32, 33):
                x = F(i, 4)
                a, b = [max(p * x + r for p, r in row) for row in rows]
                self.assertEqual(step(x), b - a)

    def test_tent(self):
        for n in range(1, 8):
            levels = [
                (((0, 0), (1, 0)), ((F(1, 2), F(1, 4**j)),)) for j in range(1, n + 1)
            ]
            with self.assertRaises(ValueError):
                envelope(levels[0])
            for i in range(2**n + 1):
                x = F(2 * i, 2**n) - 1
                for level in levels:
                    a, b = [max(p * x + r for p, r in row) for row in level]
                    x = b - a
                self.assertEqual(x, F(1 if i % 2 else -1, 4**n))

    def test_small_models(self):
        for family, h in product(TRANSITIONS, (1, 2, 8, 16)):
            check(family, h)
        for t, level in enumerate(model("Switch", 32)):
            b = switch_shift(t)
            self.assertEqual(envelope(level), Clip(1, b, b - F(1, 2), b + F(1, 2)))
        self.assertEqual(envelope(model("Wait", 32)[0]), Clip(1, F(-1, 128), 0, None))

    def test_periods_and_soft_margin(self):
        for name, period, spread in (
            ("Reset", 23, 23),
            ("Stay", 23, 23),
            ("Flip", 46, 20),
        ):
            steps = [immediate(row) for row in model(name, period)]
            shifts = [
                d.shift * (-1 if name == "Flip" and t % 2 else 1)
                for t, d in enumerate(steps)
            ]
            sums = list(accumulate(shifts, initial=F(0)))
            self.assertEqual(sums[-1], 0)
            self.assertEqual(max(sums) - min(sums), F(spread, 16))
            if name == "Reset":
                self.assertTrue(all(abs(d.shift) + abs(d.slope) <= 1 for d in steps))
                self.assertLess(1 + 2 * F(7, 32), F(7, 4))
            else:
                attenuation = prod(abs(d.slope) for d in steps[:23])
                self.assertEqual(attenuation, F(63, 64) ** 9 * F(62, 64) ** 7)
                error = 23 * F(7, 32) / (1 - attenuation)
                self.assertLess(1 + F(spread, 16) + error, 28)

    def test_switch_sign(self):
        # Worst continuation over the first block, measured in units of 1/256.
        lower = [-F(1, 2) + switch_shift(16)]
        for t in reversed(range(1, 16)):
            self.assertLess(abs(lower[-1]), F(1, 2))
            lower.append(lower[-1] + switch_shift(t))
        positive = [x for x in lower[:-1] if x > 0]
        self.assertEqual((len(positive), max(positive)), (8, F(120, 256)))
        loss = F(1, 64) ** 2 / (4 * (F(1, 2) - max(positive)))
        self.assertEqual(loss, F(1, 512))
        self.assertEqual(lower[-1] - len(positive) * loss, F(129, 256))
        # At a quarter penalty the soft difference at time one is less than 122/256.
        self.assertEqual(switch_shift(1), F(13, 256))
        self.assertLess(277**2 + 64**2, 285**2)
        self.assertGreater(21**2 + 64**2, 67**2)
        self.assertLess(F(285 - 67, 512) + switch_shift(1), F(1, 2))
        for h, num in zip(HORIZONS, (141, 133, 133, 133), strict=True):
            low, high = backward(model("Switch", h)).values[1]
            self.assertEqual(high - low, F(num, 256))
            self.assertGreater(high - low, F(1, 2))

    def test_wait_sign(self):
        for h in HORIZONS:
            w = F(1, 4 * h)
            for t in (F(1, 4), F(1, 64), F(1, 4096), w):
                if t in (w, F(1, 4096)) or (t == F(1, 64) and h == 32):
                    self.assertGreater(F(3, 4) - (h - 1) * t / 2, 0)
                elif t == F(1, 64) and h == 128:
                    high = 1 + (1 - w - 4 * t) / (w + 7 * t / 16)
                    middle = 1 + 3 * t / (w + t / 4)
                    low = 1 + t / w
                    self.assertLess(high + middle + low, h - 1)
                else:
                    c = (2 + t) / (2 + 2 * t)
                    last = c ** (h - 1)
                    self.assertLess(last - w * c * (1 - last) / (1 - c), w)


if __name__ == "__main__":
    unittest.main()
