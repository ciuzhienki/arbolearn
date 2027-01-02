"""Replay every ordered pair of paths for three rounds on two finite models."""

# usage: python3 -BS crates/bench/compare/compute/parallel/paths/oracle.py

import sys
from collections import defaultdict
from copy import deepcopy
from itertools import product
from math import exp, fsum, isclose

from pmcts import pmcts


class Binary:
    def __init__(self, stops):
        self.stops = stops

    def predict(self, s):
        return (s % 3 + 2, s % 4 + 3), (s % 7 - 3) / 8

    def step(self, s, action, rng):
        reward = ((s * 31 + 19 * action) % 11 - 5) / 8
        discount = 0 if self.stops and action and s % 3 == 0 else 0.75
        return reward, discount, (s * 2 + action) % 11


class Node:
    def __init__(self, model, state, reward=0, discount=1):
        self.state, self.r, self.d = state, reward, discount
        self.p, self.v0 = model.predict(state) if discount else ((), 0)
        self.v, self.n = self.v0, 1
        self.children = {}

    def policy(self):
        q = [None, None]
        total = weight = largest = 0
        for a, c in self.children.items():
            q[a] = c.r + c.d * c.v
            weight += self.p[a]
            total += c.n
            largest = max(largest, c.n)
        mean = sum(self.p[a] * q[a] / weight for a in self.children)
        fill = self.v0 + (mean - self.v0) * total / (1 + total)
        beta = (1 + largest) / 8
        raw = [
            p * exp(beta * (fill if v is None else v))
            for p, v in zip(self.p, q, strict=True)
        ]
        return [r / sum(raw) for r in raw], q

    def paths(self, simple):
        # Pick the midpoint of every positive selection interval to force each complete path.
        target, _ = self.policy()
        proposal = [p ** (1 if simple else 2 / 3) for p in target]
        for a, x in enumerate(proposal):
            coin = (sum(proposal[:a]) + x / 2) / sum(proposal)
            ratio = target[a] * sum(proposal) / x
            child = self.children.get(a)
            if child and child.d:
                for tail, coins, w, final, fresh in child.paths(simple):
                    yield (a,) + tail, (coin,) + coins, w * ratio, final, fresh
            else:
                yield (a,), (coin,), ratio, target[a], child is None

    def get(self, path):
        node = self
        for a in path:
            node = node.children[a]
        return node


def expand(model, root, pair, simple):
    for path, _, _, _, fresh in pair:
        if fresh:
            parent = root.get(path[:-1])
            a = path[-1]
            if a in parent.children:
                parent.children[a].n += int(simple)
            else:
                r, d, s = model.step(parent.state, a, None)
                parent.children[a] = Node(model, s, r, d)


def gather(root, pair, corrected):
    grouped = {}
    for path, _, weight, last, fresh in pair:
        if fresh and corrected:
            post, _ = root.get(path[:-1]).policy()
            weight *= post[path[-1]] / last
        value = root.get(path).v
        for i in range(len(path), -1, -1):
            key = path[:i]
            node = root.get(key)
            if i < len(path) or not fresh:
                grouped.setdefault(key, []).append((path, value, weight))
            value = node.r + node.d * value
    return grouped


def require(ok, *args):
    if not ok:
        raise AssertionError(args)


def close(a, b):
    require(isclose(a, b, rel_tol=3e-14, abs_tol=3e-14), a, b)


def update(node, rows, simple, expected):
    denom = sum(w for _, _, w in rows)
    mean = sum(w * x for _, x, w in rows) / denom
    groups = {}
    for h, _, w in rows:
        groups[h] = groups.get(h, 0) + w
    ess = denom**2 / sum(w * w for w in groups.values())
    mass = len(rows) if simple else ess
    node.v = (node.n * node.v + mass * mean) / (node.n + mass)
    node.n += mass
    close(expected.estimate, mean)
    close(expected.ess, ess)
    close(expected.particle_ess, denom**2 / sum(w * w for _, _, w in rows))
    close(expected.mass, mass)
    close(expected.value, node.v)


class Replay:
    def __init__(self, coins):
        self.coins = iter(coins)

    def random(self):
        return next(self.coins)


class Meter:
    def __init__(self, model):
        self.model = model
        self.steps = self.calls = 0

    def predict(self, state):
        self.calls += 1
        return self.model.predict(state)

    def step(self, state, action, rng):
        self.steps += 1
        return self.model.step(state, action, rng)


def nodes(tree):
    return 1 + sum(map(nodes, tree.children.values()))


def walk(root, mode, model, coins=(), depth=1):
    count = 0
    simple = mode == "simple"
    for pair in product(root.paths(simple), repeat=2):
        tree = deepcopy(root)
        expand(model, tree, pair, simple)
        rows = gather(tree, pair, mode == "pmcts")
        draws = coins + pair[0][1] + pair[1][1]
        rng = Replay(draws)
        meter = Meter(model)
        run = pmcts(
            meter,
            0,
            particles=2,
            iterations=depth,
            rng=rng,
            c_visit=1,
            c_scale=0.125,
            trace=True,
            mode=mode,
        )
        require(not tuple(rng.coins), draws)
        require(run.cost == (meter.steps, meter.calls, len(draws), nodes(tree)), draws)
        frontier = [tree.get(path) for path, _, _, _, fresh in pair if fresh]
        batch = run.rounds[-1]
        require(batch.transitions == len(frontier), draws)
        require(batch.predictions == sum(n.d > 0 for n in frontier), draws)
        require(batch.distinct == len({p[0] for p in pair}), draws)
        require(batch.roots == len({p[0][0] for p in pair}), draws)
        require(batch.depth == max(len(p[0]) for p in pair), draws)
        last = run.trace[-1]
        require(set(last.updates) == set(rows), draws)
        for key, values in rows.items():
            update(tree.get(key), values, simple, last.updates[key])
        pi, q = tree.policy()
        denom = sum(pi[i] for i in tree.children)
        require(run.action == max(sorted(tree.children), key=pi.__getitem__), draws)
        close(run.value, sum(pi[i] * q[i] / denom for i in tree.children))
        for i in range(2):
            close(run.policy[i], pi[i])
            close(run.acting[i], pi[i] / denom if i in tree.children else 0)
            if i in tree.children:
                close(run.q[i], q[i])
            else:
                require(run.q[i] is None, draws)
        count += 1
        if depth < 3:
            count += walk(tree, mode, model, draws, depth + 1)
    return count


def chances(width):
    """Integrate the two absorbing chains by the pair of child masses."""

    def odds(h, l):
        # Complete the missing action from the weighted mean of the observed ones.
        total = h + l
        mean = (0.25 * bool(h)) / (bool(h) + 8 * bool(l)) if total else 0
        fill = total * mean / (1 + total)
        beta = (50 + max(h, l)) * 0.1
        gap = (0.25 if h else fill) - (0 if l else fill)
        return exp(beta * gap) / 8

    states = {(0, 0): 1}
    for _ in range(70 // width):
        updated = defaultdict(float)
        for (h, l), mass in states.items():
            ratio = odds(h, l) ** (1 / 1.5)
            p = ratio / (1 + ratio)
            first, second = p**width, (1 - p) ** width
            updated[h + 1, l] += mass * first
            updated[h, l + 1] += mass * second
            if width > 1:
                updated[h + 1, l + 1] += mass * (1 - first - second)
        states = updated
    close(fsum(states.values()), 1)
    covered = fsum(v for (h, _), v in states.items() if h)
    played = fsum(v for (h, l), v in states.items() if h and (not l or odds(h, l) > 1))
    close(covered, 1 - 0.8**70)
    close(played / (covered if width == 1 else 6.255854815289728e-45), 1)
    print(width, "particles", "coverage", covered, "hit", played)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit(
            "usage: python3 -BS crates/bench/compare/compute/parallel/paths/oracle.py"
        )
    for stop, expected in ((False, 1514), (True, 414)):
        task = Binary(stop)
        for method in ("simple", "sis", "pmcts"):
            result = walk(Node(task, 0), method, task)
            require(result == expected, result, expected)
            print(method, "stops", stop, result, "prefixes verified")
    for size in (1, 10):
        chances(size)
