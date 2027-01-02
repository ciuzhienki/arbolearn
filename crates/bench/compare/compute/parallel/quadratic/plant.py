"""Two scalar plants. Search code can request only predictions, samples and steps."""

from hashlib import sha512
from itertools import product
from math import cos, log, log1p, sqrt, tau
from typing import NamedTuple

GAMMA, D, S, K = 0.875, 0.25, 0.5, 1 / 32
MASK = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15
ACTION, NOISE, PARENT = 0x1324632D, 0xFD823416, 0x512743AD
PRIOR = (0.25,) * 4
BUDGETS = (198, 774)
STAGES = {"development": 12, "validation": 40}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def mix(key):
    z = (key + GOLD) & MASK
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & MASK
    return z ^ (z >> 31)


def uniform(key):
    return ((mix(key) >> 12) + 0.5) * 2**-52


def normal(key):
    return sqrt(-2 * log(uniform(key))) * cos(tau * uniform(key ^ GOLD))


def edge(key, arm):
    return mix(key ^ (((arm + 1) * GOLD) & MASK))


def ticket(key, group, arm, depth=0, slot=0):
    return mix(key ^ (group << 56 | arm << 48 | depth << 32 | slot))


class Case(NamedTuple):
    key: int
    a: float
    b: float
    x: float
    y: float
    delay: int
    prior: int
    critic: int
    noisy: int


def cases(salt, index):
    h = sha512(salt + index.to_bytes(4, "little")).digest()
    a, b, x, sign, y = [
        uniform(int.from_bytes(h[j : j + 8], "little")) for j in range(0, 40, 8)
    ]
    key = int.from_bytes(h[40:48], "little")
    for delay, p, c, n in product(range(2), repeat=4):
        yield Case(
            key,
            0.55 + 0.3 * a,
            0.55 + 0.4 * b,
            (0.5 + x) * (-1 if sign < 0.5 else 1),
            delay * (y - 0.5),
            delay,
            p,
            c,
            n,
        )


class Point(NamedTuple):
    x: float
    y: float
    mean: float
    value: float


class Menu(NamedTuple):
    key: int
    state: Point
    actions: tuple
    depth: int = 0


class Model:
    def __init__(self, case):
        self._case = case
        self.calls = self.rows = self.draws = self.lengths = 0
        self.actions = ()

    def _predict(self, x, y):
        self.rows += 1
        c = self._case
        return Point(x, y, -0.4 * c.prior * x, -K * (2 * c.critic) * (x * x + y * y))

    def start(self):
        return self._predict(self._case.x, self._case.y)

    def sample(self, state, key):
        self.draws += 1
        return state.mean + S * normal(key ^ ACTION)

    def menu(self, state, key, depth=0):
        actions = tuple(self.sample(state, edge(key, arm)) for arm in range(4))
        if not self.actions:
            self.actions = actions
        return Menu(key, state, actions, depth)

    def advance(self, state, u, key):
        self.calls += 1
        c = self._case
        innovation = 0.25 * normal(key ^ NOISE) if c.noisy else 0.0
        x = c.a * state.x + (state.y if c.delay else c.b * u) + innovation
        y = c.b * u if c.delay else 0.0
        return -K * (state.x * state.x + D * u * u), self._predict(x, y)

    # PMCTS samples at the frontier. Charge every prediction even for duplicates.
    def predict(self, node):
        return PRIOR, node.state.value

    def step(self, node, arm, _rng):
        key = edge(node.key, arm)
        reward, child = self.advance(node.state, node.actions[arm], key)
        self.lengths += node.depth + 1
        return reward, GAMMA, self.menu(child, key, node.depth + 1)


class Integral(Model):
    """Privileged log ratio using coefficients of the one-step quadratic."""

    def ratio(self, state, action, beta):
        c = self._case
        v = 2 * c.critic
        h = (0 if c.delay else c.a * state.x) + c.b * state.mean
        z = (action - state.mean) / S
        linear = -2 * K * S * (D * state.mean + GAMMA * v * h * c.b)
        curve = K * S**2 * (D + GAMMA * v * c.b**2)
        t = 2 * beta * curve
        return beta * (linear * z - curve * z**2) + 0.5 * (
            log1p(t) - (beta * linear) ** 2 / (1 + t)
        )
