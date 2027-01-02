"""A sufficient test for an affine action difference on a shared graph."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cached_property
from typing import NamedTuple


class Edge(NamedTuple):
    child: int
    scale: F = F(1)
    reward: F = F(0)
    mass: F = F(1)


class Graph(NamedTuple):
    """Unknown leaves come first. The remaining nodes refer to earlier indices."""

    leaves: int
    nodes: tuple
    roots: tuple

    def check(self, paid):
        def valid(i, stop):
            return type(i) is int and 0 <= i < stop

        def rational(x):
            return type(x) in (F, int)

        if type(self.leaves) is not int or self.leaves < 1:
            raise ValueError("empty input")
        for i, x in paid.items():
            if not valid(i, self.leaves) or not rational(x) or abs(x) > 1:
                raise ValueError("invalid observation")
        for j, (op, edges) in enumerate(self.nodes, self.leaves):
            if op not in {"min", "max", "chance"} or not edges:
                raise ValueError("invalid operation")
            for edge in edges:
                if not valid(edge.child, j) or not all(map(rational, edge[1:])):
                    raise ValueError("invalid edge")
                if abs(edge.scale) > 1 or edge.mass <= 0:
                    raise ValueError("invalid scale or mass")
                if op != "chance" and edge.mass != 1:
                    raise ValueError("mass outside chance")
            if op == "chance" and sum(e.mass for e in edges) != 1:
                raise ValueError("invalid chance law")
        if not self.roots or any(
            not root or not all(valid(i, self.leaves + len(self.nodes)) for i in root)
            for root in self.roots
        ):
            raise ValueError("invalid root")

    def bounds(self, paid):
        """Value intervals and edges that suffice throughout the remaining box."""
        self.check(paid)
        boxes = [(paid.get(i, -1), paid.get(i, 1)) for i in range(self.leaves)]
        chosen = []
        for op, edges in self.nodes:
            options = [
                sorted(e.reward + e.scale * x for x in boxes[e.child]) for e in edges
            ]
            if op == "chance":
                boxes.append(
                    tuple(
                        sum(e.mass * v for e, v in zip(edges, end, strict=True))
                        for end in zip(*options, strict=True)
                    )
                )
                chosen.append(edges)
                continue
            reduce = max if op == "max" else min
            boxes.append(tuple(map(reduce, zip(*options, strict=True))))
            # Orient every local test as a maximum. An exact tie suffices for value.
            sign = 1 if op == "max" else -1
            low, high = (0, 1) if op == "max" else (1, 0)
            i = max(range(len(edges)), key=lambda j: sign * options[j][low])
            fixed = all(
                i == j or sign * options[i][low] >= sign * pair[high]
                for j, pair in enumerate(options)
            )
            chosen.append((edges[i],) if fixed else ())
        return boxes, chosen

    def margin(self, root, paid=None):
        """Return the first score minus the second, or None if unresolved."""
        paid = {} if paid is None else paid
        boxes, choices = self.bounds(paid)
        a, b = self.roots[root]
        net = [F(0)] * len(boxes)
        net[a] += 1
        net[b] -= 1
        intercept = F(0)
        for i in reversed(range(self.leaves, len(net))):
            if not net[i]:
                continue
            edges = choices[i - self.leaves]
            if not edges:
                return None
            for e in edges:
                weight = net[i] * e.mass
                intercept += weight * e.reward
                net[e.child] += weight * e.scale
        for i, x in paid.items():
            intercept += net[i] * x
            net[i] = F(0)
        return Margin(intercept, tuple(net[: self.leaves]))

    def limit(self, leaf, paid=None):
        """Bound the gain in summed local certificates given existing answers."""
        paid = {} if paid is None else paid
        _, choices = self.bounds(paid)
        if type(leaf) is not int or not 0 <= leaf < self.leaves:
            raise ValueError("invalid leaf")
        if leaf in paid:
            return F(0)
        slopes = [(F(i == leaf),) * 2 for i in range(self.leaves)]
        for (op, edges), fixed in zip(self.nodes, choices, strict=True):
            terms = [
                sorted(e.mass * e.scale * x for x in slopes[e.child])
                for e in fixed or edges
            ]
            if op == "chance":
                slopes.append(tuple(map(sum, zip(*terms, strict=True))))
            else:
                slopes.append((min(a for a, _ in terms), max(b for _, b in terms)))
        return 2 * sum(
            max(slopes[i][1] for i in root) - min(slopes[i][0] for i in root)
            for root in self.roots
            if len(root) > 1
        )


@dataclass(frozen=True)
class Margin:
    center: F
    slopes: tuple

    @cached_property
    def radius(self):
        return sum(map(abs, self.slopes), F(0))

    @property
    def gap(self):
        return max(0, self.radius - abs(self.center))

    def order(self):
        return sorted(
            (i for i, c in enumerate(self.slopes) if c),
            key=lambda i: -abs(self.slopes[i]),
        )

    def decide(self, read, budget):
        """Read distinct leaves until certified. Return slot, gap, and queries."""
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid budget")
        d, radius = self.center, self.radius
        queries = 0
        for i in self.order():
            if queries >= budget or radius <= abs(d):
                break
            x = read(i)
            if type(x) not in (F, int) or abs(x) > 1:
                raise ValueError("invalid observation")
            d += self.slopes[i] * x
            radius -= abs(self.slopes[i])
            queries += 1
        return int(d < 0), max(0, radius - abs(d)), queries

    def guarantees(self):
        """Least possible improvement for each prefix in decreasing slope magnitude."""
        mass = F(0)
        yield mass
        for i in self.order():
            mass += abs(self.slopes[i])
            yield max(0, mass - abs(self.center))


def _checked(margins):
    size = None
    for margin in margins:
        if margin is None:
            raise ValueError("require certified affine differences")
        if size is not None and len(margin.slopes) != size:
            raise ValueError("inconsistent leaf counts")
        size = len(margin.slopes)
        yield margin


def gain(margins, leaf):
    """Guaranteed, uniform, and possible reductions in summed local certificates."""
    events = defaultdict(F)
    before = value = F(0)
    for margin in _checked(margins):
        if type(leaf) is not int or not 0 <= leaf < len(margin.slopes):
            raise ValueError("invalid leaf")
        c = margin.slopes[leaf]
        a = abs(c)
        height = margin.radius - a
        before += margin.gap
        value += max(0, height - abs(margin.center - c))
        if a and height:
            # The remaining gap is triangular. Track changes of slope from left to right.
            middle = F(-margin.center, c)
            half = F(height, a)
            for x, step in ((middle - half, a), (middle, -2 * a), (middle + half, a)):
                if x < 1:
                    events[max(-1, x)] += step
    events[1] = F(0)
    low = high = value
    slope = mean = F(0)
    last = -1
    for x, step in sorted(events.items()):
        end = value + slope * (x - last)
        mean += (x - last) * (value + end) / 4
        low, high = min(low, end), max(high, end)
        value, last = end, x
        slope += step
    return before - high, before - mean, before - low


def allocate(margins, budget):
    """Static plan maximizing guaranteed reduction on disjoint supports.

    Zero guaranteed gain permits an empty plan even when an answer could help.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    used = set()
    best = [(F(0), 0, ())] * (budget + 1)
    for margin in _checked(margins):
        active = set(margin.order())
        if used & active:
            raise ValueError("overlapping leaf sets")
        used.update(active)
        curve = tuple(margin.guarantees())
        best = [
            max(
                (best[b - i][0] + gain, best[b - i][1] - i, (*best[b - i][2], i))
                for i, gain in enumerate(curve[: b + 1])
            )
            for b in range(budget + 1)
        ]
    gain, _, plan = best[-1]
    return gain, plan
