"""Five decisions under public forecasts and independently selected dynamics."""

from hashlib import sha256
from itertools import product
from random import Random
from typing import NamedTuple

TASKS = ("Aim", "Lights")
CASES = tuple(product((0, 1), repeat=3))
BUDGETS = (70, 390)
STAGES = {"development": 16, "validation": 48}
ACTIONS = range(6)
SCALE = 512
ONES = (1,) * 6
END = (5, 0, 0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(salt, key):
    return int.from_bytes(sha256(salt + key.encode()).digest()[:4], "little")


class World(NamedTuple):
    task: str
    start: tuple
    target: tuple
    weight: tuple
    fault: int
    shift: int
    order: tuple

    @property
    def identity(self):
        # Exclude action names and the optional distortion.
        return self[:5]


def instance(salt, task, i):
    prefix = f"{task}/{i}"
    rng = Random(number(salt, prefix))
    order = list(ACTIONS)
    rng.shuffle(order)
    if task == "Aim":
        world = World(
            task,
            (0, rng.randint(-6, 6), rng.randint(-2, 2)),
            tuple(rng.randint(-6, 6) for _ in range(5)),
            tuple(rng.randint(3, 8) for _ in range(5)),
            rng.choice((-1, 1)),
            rng.choice((-1, 1)),
            tuple(order),
        )
    else:
        require(task == "Lights", "unknown task")
        world = World(
            task,
            (0, rng.randrange(64), 0),
            (rng.randrange(64),),
            tuple(rng.randint(32, 80) for _ in ACTIONS),
            rng.randrange(6),
            1,
            tuple(order),
        )
    return world, number(salt, prefix + "/play")


def clip(x, bound):
    return max(-bound, min(bound, x))


def turn(bits, n):
    return ((bits >> n) | bits << (6 - n)) & 63


def mismatch(world, bits):
    wrong = world.target[0] ^ bits
    return -sum(w for i, w in enumerate(world.weight) if wrong >> i & 1)


def transition(world, state, a, faulty):
    if state == END:
        return END, 0
    t, x, v = state
    key = world.order[a]
    if world.task == "Aim":
        impulse = (-3, -2, -1, 1, 2, 3)[key]
        speed = clip(v + impulse + (0 if faulty else world.fault), 2)
        pos = clip(x + speed, 6)
        reward = -world.weight[t] * abs(pos - world.target[t]) - abs(impulse)
        return END if t == 4 else (t + 1, pos, speed), reward
    mask = (1 << key) | (1 << ((key + 1) % 6))
    if not faulty and key == world.fault:
        mask |= 1 << ((key + 2) % 6)
    after = turn(x ^ (mask & (63 >> t)), 1)
    return (END, mismatch(world, after)) if t == 4 else ((t + 1, after, 0), 0)


def forecast(world, state, distorted):
    if state == END:
        return 0
    t, x, _ = state
    if world.task == "Aim":
        pos = clip(x + world.shift * 6 * distorted, 6)
        return -sum(world.weight[j] * abs(pos - world.target[j]) for j in range(t, 5))
    return mismatch(world, turn(x, 5 - t + distorted))


def heuristic(world, state):
    if state == END:
        return ONES
    score = []
    for a in ACTIONS:
        nxt, reward = transition(world, state, a, True)
        score.append(
            reward + (forecast(world, nxt, 0) if world.task == "Lights" else 0)
        )
    return tuple(1 << sum(z < x for z in score) for x in score)


class Node(NamedTuple):
    state: tuple
    weights: tuple
    estimates: tuple
    edges: tuple


def graph(world, faulty):
    """Build reachable states. Place the root first and the absorbing state last."""
    states = [world.start]
    lookup = {world.start: 0}
    rows = []
    for s in states:
        edges = []
        for a in ACTIONS:
            child, r = transition(world, s, a, faulty)
            if child not in lookup:
                lookup[child] = len(states)
                states.append(child)
            edges.append((lookup[child], r))
        values = tuple(forecast(world, s, b) for b in (0, 1))
        rows.append(Node(s, heuristic(world, s), values, tuple(edges)))
    require(states[-1] == END, "sink")
    return tuple(rows)


def best(values):
    return max(range(len(values)), key=values.__getitem__)


def solve(rows, *, greedy=False):
    """Integer returns conditional on each first choice at every state."""
    values = [0] * len(rows)
    q = [(0,) * 6] * len(rows)
    for s in range(len(rows) - 2, -1, -1):
        row = rows[s]
        q[s] = tuple(r + values[j] for j, r in row.edges)
        values[s] = q[s][best(row.weights)] if greedy else max(q[s])
    return q


def diagnostics(rows, q):
    """Average equally over levels, then states within a level."""
    y = q[0]
    z = max(y)
    prior = rows[0].weights
    result = []
    for weights in (ONES, prior):
        expected = sum((z - v) * w for v, w in zip(y, weights, strict=True))
        result.extend(
            (
                (z - y[best(weights)]) / SCALE,
                expected / sum(weights) / SCALE,
                int(any(y[a] == z and weights[a] == max(weights) for a in ACTIONS)),
            )
        )
    for b in (0, 1):
        levels = []
        for t in range(1, 5):
            errors = [
                abs(row.estimates[b] - max(q[i]))
                for i, row in enumerate(rows)
                if row.state[0] == t
            ]
            levels.append(sum(errors) / len(errors))
        result.append(sum(levels) / (4 * SCALE))
    return tuple(result)


class Table:
    """Supply a model without any exact solution or access to the real task."""

    def __init__(self, rows, informed, distorted):
        self.weights = [r.weights if informed else ONES for r in rows]
        self.predictions = [
            (tuple(w / sum(ws) for w in ws), r.estimates[distorted] / SCALE)
            for ws, r in zip(self.weights, rows, strict=True)
        ]
        self.edges = [tuple((r / SCALE, 1, j) for j, r in row.edges) for row in rows]
        self.reset()

    def reset(self):
        self.calls = self.steps = self.padded = 0
        self.mask = 0

    def predict(self, state):
        self.calls += 1
        return self.predictions[state]

    def step(self, state, action, rng):
        self.steps += 1
        self.mask |= (state == 0) << action
        self.padded += state == len(self.edges) - 1
        return self.edges[state][action]

    def export(self):
        for ws, (_, v), links in zip(
            self.weights, self.predictions, self.edges, strict=True
        ):
            edges = " ".join(
                f"{w} {j} {r}" for w, (r, _, j) in zip(ws, links, strict=True)
            )
            yield f"0 {v} {edges}"
