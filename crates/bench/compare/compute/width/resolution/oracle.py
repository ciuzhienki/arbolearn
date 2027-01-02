"""Exact one-query responses for tiny graphs, including switching hard choices."""

from fractions import Fraction as F
from itertools import combinations, pairwise, product
from typing import NamedTuple


def _at(form, point):
    return form[0] + sum(a * x for a, x in zip(form[1:], point, strict=True))


def _intersection(active):
    """Solve n equations in n variables. Column zero holds the constant."""
    rows = list(active)
    for i in range(len(rows)):
        k = i + 1
        pivot = next((j for j in range(i, len(rows)) if rows[j][k]), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        lead = rows[i][k]
        rows[i] = [t / lead for t in rows[i]]
        for j, row in enumerate(rows):
            if i != j and row[k]:
                rows[j] = [a - row[k] * b for a, b in zip(row, rows[i], strict=True)]
    return tuple(-row[0] for row in rows)


def _cells(graph, free, paid):
    """Enumerate simultaneous replies. Keep every feasible vertex of every cell."""
    n = len(free)
    axes = [tuple(F(i == j) for j in free) for i in range(graph.leaves)]
    bounds = [(F(1), *(s * v for v in axes[i])) for i in free for s in (1, -1)]
    slots = [range(len(edges) if op != "chance" else 1) for op, edges in graph.nodes]
    for choices in product(*slots):
        forms = [(F(paid.get(i, 0)), *axis) for i, axis in enumerate(axes)]
        constraints = list(bounds)
        for (op, edges), pick in zip(graph.nodes, choices, strict=True):
            actions = []
            for edge in edges:
                row = [edge.scale * x for x in forms[edge.child]]
                row[0] += edge.reward
                actions.append(tuple(edge.mass * x for x in row))
            if op == "chance":
                forms.append(tuple(map(sum, zip(*actions, strict=True))))
            else:
                chosen = actions[pick]
                forms.append(chosen)
                sign = 1 if op == "max" else -1
                constraints.extend(
                    tuple(sign * (a - b) for a, b in zip(chosen, other, strict=True))
                    for other in actions
                    if other != chosen
                )
        cell = {}
        for active in combinations(constraints, n):
            point = _intersection(active)
            if point is not None and all(_at(c, point) >= 0 for c in constraints):
                cell[point] = tuple(_at(form, point) for form in forms)
        if cell:
            yield cell


class Gain(NamedTuple):
    guaranteed: F
    uniform: F
    possible: F


class Oracle:
    """Sum of separately minimized root certificates over a common box."""

    def __init__(self, graph, paid=None):
        paid = {} if paid is None else paid
        graph.check(paid)
        self.free = [i for i in range(graph.leaves) if i not in paid]
        self.cells = tuple(_cells(graph, self.free, paid))
        self.roots = graph.roots
        self.decisions = tuple(self._best(root) for root in self.roots)
        self.gap = sum(loss for loss, _ in self.decisions)

    def _best(self, root):
        """Commit to one action before the unknowns are chosen."""
        return min(
            (
                max(
                    q[b] - q[a]
                    for cell in self.cells
                    for q in cell.values()
                    for b in root
                ),
                slot,
            )
            for slot, a in enumerate(root)
        )

    def _segments(self, j, root, action):
        """Project each cell onto one leaf and each signed rival advantage."""
        lines = set()
        for cell in self.cells:
            for (left, p), (right, q) in combinations(
                sorted(cell.items(), key=lambda pair: pair[0][j]), 2
            ):
                l, r = left[j], right[j]
                if l == r:
                    continue
                for b in root:
                    u, v = p[b] - p[action], q[b] - q[action]
                    slope = (v - u) / (r - l)
                    lines.add((l, r, slope, u - l * slope))
        return lines

    def response(self, leaf):
        """Knots of the total remaining gap, allowing a fresh decision at each root."""
        j = self.free.index(leaf)
        groups = [[self._segments(j, root, a) for a in root] for root in self.roots]
        lines = set().union(*(s for group in groups for s in group))
        knots = {x for l, r, _, _ in lines for x in (l, r)}
        for (l, r, a, b), (u, v, c, d) in combinations(lines, 2):
            if a != c:
                x = (d - b) / (a - c)
                if l < x < r and u < x < v:
                    knots.add(x)

        def worst(segments, x):
            return max(a * x + b for l, r, a, b in segments if l <= x <= r)

        return [
            (x, sum(min(worst(s, x) for s in group) for group in groups))
            for x in sorted(knots)
        ]

    def gain(self, leaf):
        points = self.response(leaf)
        low = min(y for _, y in points)
        high = max(y for _, y in points)
        mean = sum((b - a) * (u + v) / 4 for (a, u), (b, v) in pairwise(points))
        return Gain(self.gap - high, self.gap - mean, self.gap - low)
