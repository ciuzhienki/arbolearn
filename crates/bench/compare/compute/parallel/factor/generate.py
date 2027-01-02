"""Build immutable-by-convention evidence without invoking a policy improvement rule."""

from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil, isfinite, sqrt
from typing import NamedTuple


@dataclass
class Cost:
    """Work to produce one set of model observations and one graph representation."""

    predictions: int = 0
    terminals: int = 0
    expansions: int = 0
    transitions: int = 0
    offsets: int = 0
    draws: int = 0
    unused: int = 0
    text_bytes: int = 0
    packed_bytes: int = 0
    label_bytes: int = 0
    tape_bytes: int = 0

    @property
    def queries(self):
        return self.predictions + self.terminals


class Evidence(NamedTuple):
    graph: dict
    labels: tuple
    cost: Cost


class _Observation(NamedTuple):
    key: object
    prior: tuple
    value: float


class Tape(NamedTuple):
    """Paths start after one shared root observation. Each event records the action, reward, scale, and next observation."""

    root: _Observation
    paths: tuple
    cost: Cost


@dataclass(eq=False)
class _Node:
    observation: _Observation
    penalty: float
    mix: float = 0.0
    edges: dict = field(default_factory=dict)

    def add(self, action, weight, reward, discount, child):
        if discount == 0 and child.observation.prior:
            raise ValueError("zero discount requires a terminal successor")
        self.edges.setdefault(action, []).append((weight, reward, discount, child))


def _count(x, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return x


def _number(x):
    if type(x) not in (float, int, Fraction):
        raise ValueError("expected a real number")
    try:
        result = float(x)
    except OverflowError as error:
        raise ValueError("input exceeds binary64 range") from error
    if not isfinite(result) or (result == 0 and x != 0):
        raise ValueError("expected finite binary64 without underflow to zero")
    return result


def _positive(x):
    x = _number(x)
    if x <= 0:
        raise ValueError("weight or penalty must be positive")
    return x


def _transition(reward, discount):
    r, d = _number(reward), _number(discount)
    if abs(d) > 1:
        raise ValueError("invalid signed discount")
    return r, d


def _observe(key, predict, cost):
    prior, value = predict(key)
    p = tuple(map(_number, prior))
    if not p:
        cost.terminals += 1
    elif min(p) < 0 or max(p) == 0:
        raise ValueError("need nonnegative weights with positive total")
    else:
        cost.predictions += 1
    return _Observation(key, p, _number(value))


def _points(prior, n, offset):
    """Exact systematic counts for binary64 weights and a ticket in [0,1)."""
    if type(offset) not in (float, int, Fraction) or not 0 <= offset < 1:
        raise ValueError("ticket outside [0,1)")
    p = tuple(map(Fraction, prior))
    width = Fraction(n, 1) / sum(p)
    position = -Fraction(offset)
    previous = 0
    for i, weight in enumerate(p):
        position += width * weight
        end = ceil(position)
        if end > previous:
            yield i, end - previous
        previous = end


def text(graph):
    """Serialize one graph to the common line format, without local action labels."""
    levels, states, actions, outcomes = (
        graph[k] for k in ("levels", "states", "actions", "outcomes")
    )
    header = (len(levels) - 1, len(states), len(actions), len(outcomes))
    return "".join(
        " ".join(map(str, row)) + "\n"
        for row in (header, levels, *states, *actions, *outcomes)
    )


def _pack(levels, cost):
    nodes = [s for layer in levels for s in layer]
    index = {s: i for i, s in enumerate(nodes)}
    ends, states, actions, outcomes, labels = [0], [], [], [], []
    for layer in levels:
        for node in layer:
            row = node.observation
            labels.append(tuple(sorted(node.edges)))
            for a in labels[-1]:
                for w, r, d, child in node.edges[a]:
                    outcomes.append((w, r, d, index[child]))
                actions.append((row.prior[a], len(outcomes)))
            states.append(
                (row.value, node.mix if node.edges else 1.0, node.penalty, len(actions))
            )
        ends.append(len(states))
    graph = {"levels": ends, "states": states, "actions": actions, "outcomes": outcomes}
    fields = 4 + len(ends) + 4 * len(states) + 2 * len(actions) + 4 * len(outcomes)
    ledger = replace(
        cost,
        text_bytes=len(text(graph).encode("ascii")),
        packed_bytes=8 * fields,
        label_bytes=8 * len(actions),
    )
    return Evidence(graph, tuple(labels), ledger)


def enumerate_model(root, depth, *, predict, outcomes, penalty=1.0):
    """Unroll a finite Markov model by time. Query each reachable state once per level."""
    _count(depth)
    t = _positive(penalty)
    cost = Cost()
    levels = [[_Node(_observe(root, predict, cost), t)]]
    for _ in range(depth):
        targets = {}
        for node in levels[-1]:
            obs = node.observation
            for a, p in enumerate(obs.prior):
                if not p:
                    continue
                cost.expansions += 1
                for weight, reward, scale, child in outcomes(obs.key, a):
                    cost.transitions += 1
                    w = _positive(weight)
                    r, d = _transition(reward, scale)
                    if child not in targets:
                        targets[child] = _Node(_observe(child, predict, cost), t)
                    node.add(a, w, r, d, targets[child])
                if a not in node.edges:
                    raise ValueError("positive action has no outcomes")
        if not targets:
            break
        levels.append(list(targets.values()))
    return _pack(levels, cost)


def allocated(root, credits, c, *, predict, step, offset, max_depth=None):
    """Give every occurrence its own credits, prediction vote, and deterministic transition."""
    _count(credits, 1)
    if max_depth is not None:
        _count(max_depth)
    c = _positive(c)
    cost = Cost()
    pending = [(_Node(_observe(root, predict, cost), c), credits, ())]
    levels = []
    while pending:
        levels.append([node for node, _, _ in pending])
        following = []
        for node, n, path in pending:
            obs = node.observation
            if not obs.prior or n == 1 or len(path) == max_depth:
                cost.unused += n - 1
                continue
            node.mix = 1 / n
            node.penalty = _positive(c / sqrt(n - 1))
            cost.offsets += 1
            for a, count in _points(obs.prior, n - 1, offset(path)):
                cost.expansions += 1
                cost.transitions += 1
                reward, scale, child = step(obs.key, a)
                r, d = _transition(reward, scale)
                target = _Node(_observe(child, predict, cost), c)
                node.add(a, 1.0, r, d, target)
                following.append((target, count, path + (a,)))
        pending = following
    return _pack(levels, cost)


def rollouts(root, depth, count, *, predict, step, draw):
    """Sample complete trajectories with a shared initial query and fixed observation priors."""
    _count(depth)
    _count(count, 1)
    cost = Cost()
    initial = _observe(root, predict, cost)
    paths = [[] for _ in range(count)]
    active = [(i, initial) for i in range(count)] if initial.prior else []
    for t in range(depth):
        if not active:
            break
        following = []
        for lane, row in active:
            cost.draws += 1
            ((a, _),) = _points(row.prior, 1, draw(lane, t))
            cost.expansions += 1
            cost.transitions += 1
            reward, scale, key = step(row.key, a)
            r, d = _transition(reward, scale)
            child = _observe(key, predict, cost)
            if not d and child.prior:
                raise ValueError("zero discount requires a terminal successor")
            paths[lane].append((a, r, d, child))
            if child.prior:
                following.append((lane, child))
        active = following
    cost.unused = count * depth - cost.transitions
    weights = len(initial.prior) + sum(
        len(event[-1].prior) for path in paths for event in path
    )
    cost.tape_bytes = 8 * (
        1 + count + 3 * cost.queries + 3 * cost.transitions + weights
    )
    return Tape(initial, tuple(map(tuple, paths)), cost)


def empirical(tape, *, merge=False, penalty=1.0):
    """Replay an observed path tape. Opt into merging only with a valid Markov key."""
    t = _positive(penalty)
    if type(merge) is not bool:
        raise ValueError("merging must be an explicit boolean")
    initial = _Node(tape.root, t)
    levels = [[initial]]
    current = [initial] * len(tape.paths)
    for depth in range(max(map(len, tape.paths))):
        targets = {}
        for lane, path in enumerate(tape.paths):
            if depth >= len(path):
                continue
            a, r, d, child = path[depth]
            key = child.key if merge else lane
            if key not in targets:
                targets[key] = _Node(child, t)
            target = targets[key]
            if (target.observation.prior, target.observation.value) != (
                child.prior,
                child.value,
            ):
                raise ValueError("a merged key has conflicting predictions")
            current[lane].add(a, 1.0, r, d, target)
            current[lane] = target
        levels.append(list(targets.values()))
    if merge:
        for level in levels:
            for node in level:
                for a, events in node.edges.items():
                    grouped = {}
                    for _, r, d, child in events:
                        key = r, d, child
                        grouped[key] = grouped.get(key, 0) + 1
                    node.edges[a] = [
                        (float(count), *key) for key, count in grouped.items()
                    ]
    return _pack(levels, tape.cost)
