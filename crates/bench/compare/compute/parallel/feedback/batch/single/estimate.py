"""Exact conditional gradients with no dense prior, student or teacher scan."""

from fractions import Fraction as F
from itertools import combinations


class Conditional:
    """Inputs are paid masses and scores, in terminal-first production order."""

    def __init__(self, p, m, x, s):
        self.p, self.m, self.x = (tuple(map(F, r)) for r in (p, m, x))
        self.s = F(s)
        self.v = 1 - self.s
        if not 0 < s < 1 or len(p) != len(m) or len(m) != len(x) or not p:
            raise ValueError("invalid dimensions or floor")
        if (
            min(self.p) <= 0
            or sum(self.p) > 1
            or not all(self.s <= z <= 1 for z in self.m + self.x)
        ):
            raise ValueError("invalid mass or score")
        self.d = len(p)
        self.index = range(self.d)
        self.h = [a * b for a, b in zip(self.p, self.m, strict=True)]
        self.z = [a * (b - self.s) for a, b in zip(self.p, self.x, strict=True)]
        self.visible = []
        self.hidden = []
        self.stop = []
        self.dx = []
        pm = px = F(0)
        reach = gap = F(1)
        self.probability = self.s * self.p[0]
        for i in self.index:
            self.visible.append(reach * self.m[i] / self.v if i else F(0))
            if i:
                self.probability *= self.v * self.p[i]
                reach *= (1 - self.m[i]) / self.v
            gap -= self.v * self.p[i]
            pm += self.p[i] * (self.m[i] - self.s)
            px += self.z[i]
            self.stop.append(gap)
            self.dx.append(gap + px)
            self.hidden.append(reach / (gap + pm))
            reach = self.hidden[-1] * gap
            self.probability /= gap

    def rows(self):
        """Yield conditional marked-pair weights in reverse discovery order."""
        tail = [F(0)] * self.d
        tail[0] = F(1)
        saved = [F(0)] * self.d
        for k in reversed(self.index):
            r = [
                (self.stop[k] * tail[j] + (self.z[j] if j <= k else 0)) / self.dx[k]
                for j in self.index
            ]
            for j in self.index:
                saved[j] += self.hidden[k] * r[j]
            yield k, [self.visible[k] * r[j] + self.h[k] * saved[j] for j in self.index]
            tail = [(1 - self.x[k]) / self.v * y for y in r]
            tail[k] += (self.x[k] - self.s) / self.v

    def apply(self, values, reverse=False):
        """Multiply one vector by the same weights or their transpose in O(D)."""
        out = [F(0)] * self.d
        if not reverse:
            first = F(0)
            for j in self.index:
                first += self.z[j] * values[j]
            saved = F(0)
            tail = values[0]
            for k in reversed(self.index):
                r = (self.stop[k] * tail + first) / self.dx[k]
                saved += self.hidden[k] * r
                out[k] = self.visible[k] * r + self.h[k] * saved
                first -= self.z[k] * values[k]
                tail = ((1 - self.x[k]) * r + (self.x[k] - self.s) * values[k]) / self.v
        else:
            carry = prefix = F(0)
            terms = []
            for k in self.index:
                prefix += self.h[k] * values[k]
                here = self.visible[k] * values[k] + self.hidden[k] * prefix
                if k:
                    out[k] += carry * (self.x[k] - self.s) / self.v
                    here += carry * (1 - self.x[k]) / self.v
                terms.append(here / self.dx[k])
                carry = self.stop[k] * terms[-1]
            out[0] += carry
            total = F(0)
            for k in reversed(self.index):
                total += terms[k]
                out[k] += self.z[k] * total
        return out

    def gradient(self, kernel=None):
        ratios = [f / z for f, z in zip(self.x, self.m, strict=True)]
        result = [F(0)] * self.d
        for i, row in self.rows():
            for j, weight in enumerate(row):
                a, b = ratios[i], ratios[j]
                value = weight * ((b - a) / (b + a) if kernel is None else kernel(a, b))
                result[i] += value
                result[j] -= value
        return tuple(result)

    def unordered(self):
        """Independent subset transform. O(D² 2^D) arithmetic on tiny menus."""
        prob = F(0)
        correction = [F(0)] * self.d
        for size in range(1, self.d + 1):
            for subset in combinations(self.index, size):
                mass = sum(self.p[i] for i in subset)
                gm = 1 - sum(self.p[i] * (1 - self.m[i]) for i in subset)
                gx = 1 - sum(self.p[i] * (1 - self.x[i]) for i in subset)
                c = (-1) ** (self.d - size) * self.s / (1 - self.v * mass)
                prob += c * mass
                for i, j in combinations(subset, 2):
                    a = self.m[i] * self.x[j]
                    b = self.m[j] * self.x[i]
                    strength = (1 - mass) * (self.m[i] + self.m[j]) + mass * (a + b)
                    amount = (
                        c
                        * self.p[i]
                        * self.p[j]
                        * strength
                        * (a - b)
                        / ((a + b) * gm * gx)
                    )
                    correction[i] += amount
                    correction[j] -= amount
        return prob, tuple(value / prob for value in correction)
