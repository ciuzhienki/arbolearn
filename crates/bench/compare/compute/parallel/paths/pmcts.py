"""Scalar references for Algorithms 1 and 2 of arXiv:2605.08982v4."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from typing import NamedTuple


class Update(NamedTuple):
    estimate: float
    particle_ess: float
    ess: float
    mass: float
    value: float


class Batch(NamedTuple):
    transitions: int
    predictions: int
    selections: int
    depth: int
    distinct: int
    roots: int
    root: Update


class Cost(NamedTuple):
    transitions: int
    predictions: int
    selections: int
    nodes: int


class _Path(NamedTuple):
    copies: int
    log_weight: float
    log_correction: float
    reward_to_go: float


class Trace(NamedTuple):
    paths: dict[tuple, _Path]
    updates: dict[tuple, Update]


class Result(NamedTuple):
    policy: tuple
    acting: tuple
    action: int
    value: float
    q: tuple
    cost: Cost
    rounds: tuple[Batch, ...]
    trace: tuple[Trace, ...]


@dataclass
class _Node:
    state: object
    prior: tuple
    prediction: float
    reward: float
    discount: float
    mass: float
    value: float


def _number(x):
    x = float(x)
    if not isfinite(x):
        raise ValueError("finite inputs and estimates required")
    return x


def _node(model, state, reward=0, discount=1, mass=1):
    if not 0 <= discount <= 1:
        raise ValueError("discount outside [0, 1]")
    if not discount:
        return _Node(None, (), 0, reward, 0, mass, 0)
    prior, value = model.predict(state)
    prior = tuple(map(_number, prior))
    if not any(prior) or min(prior) < 0:
        raise ValueError("expected nonnegative priors with positive total")
    v = _number(value)
    return _Node(state, prior, v, reward, discount, mass, v)


def _prob(logits):
    """Normalize in log space. Reject accidental loss of positive support."""
    peak = max(x for x in logits if x is not None)
    raw = tuple(exp(x - peak) if x is not None else 0 for x in logits)
    total = fsum(raw)
    probs = tuple(x / total for x in raw)
    if any(not p and z is not None for p, z in zip(probs, logits, strict=True)):
        raise ArithmeticError("positive weight underflows binary64")
    return probs


def _policy(tree, path, visit, scale):
    """Apply Equations 2 and 45 to 47 with the current masses of the children."""
    row = tree[path]
    kids = [tree.get(path + (a,)) for a in range(len(row.prior))]
    q = tuple(
        _number(k.reward + k.discount * k.value) if k is not None else None
        for k in kids
    )
    seen = [a for a, k in enumerate(kids) if k is not None]
    fill = row.prediction
    if seen and len(seen) < len(kids):
        n = fsum(kids[a].mass for a in seen)
        peak = max(row.prior[a] for a in seen)
        weight = fsum(row.prior[a] / peak for a in seen)
        mean = fsum((row.prior[a] / peak) / weight * q[a] for a in seen)
        fill = _number((fill + n * mean) / (1 + n))
    beta = _number((visit + max((kids[a].mass for a in seen), default=0)) * scale)
    completed = [fill if x is None else x for x in q]
    best = max(x for a, x in enumerate(completed) if row.prior[a])
    logits = [
        _number(log(p) + beta * (x - best)) if p else None
        for p, x in zip(row.prior, completed, strict=True)
    ]
    return _prob(logits), q


def _sample(probs, rng):
    u = rng.random()
    if not 0 <= u < 1:
        raise ValueError("random draw outside [0, 1)")
    for a, p in enumerate(probs):
        if u < p:
            return a
        u -= p
    return max(i for i, p in enumerate(probs) if p)


class _Draw(NamedTuple):
    path: tuple
    frontier: bool
    log_weight: float
    log_target: float


def _select(tree, cache, rng, eta, rule):
    path = ()
    ratios = []
    while True:
        if path not in cache:
            pi, _ = _policy(tree, path, *rule)
            proposal = pi
            if eta != 1:
                center = log(max(pi))
                proposal = _prob(
                    [_number((log(p) - center) / eta) if p else None for p in pi]
                )
            cache[path] = pi, proposal
        pi, proposal = cache[path]
        a = _sample(proposal, rng)
        ratios.append(log(pi[a]) - log(proposal[a]))
        path += (a,)
        if path not in tree or not tree[path].discount:
            return _Draw(path, path not in tree, fsum(ratios), log(pi[a]))


def _expand(model, tree, draws, simple, model_rng):
    """Evaluate every frontier row. Retain one node per complete history."""
    transitions = predictions = 0
    for (path, frontier, _, _), copies in draws.items():
        if not frontier:
            continue
        parent = tree[path[:-1]].state
        for _ in range(copies):
            reward, discount, child = model.step(parent, path[-1], model_rng)
            row = _node(
                model,
                child,
                _number(reward),
                _number(discount),
                copies if simple else 1,
            )
            if path in tree and row != tree[path]:
                raise ValueError(
                    "identical paths require deterministic transitions and evaluations"
                )
            tree[path] = row
            transitions += 1
            predictions += int(row.discount > 0)
    return transitions, predictions


def _returns(tree, draws, retrospective, rule):
    """Correct the last ratio after expansion, before any history update."""
    paths = {}
    rows = defaultdict(list)
    after = {}
    for (path, frontier, weight, target), copies in draws.items():
        correction = 0
        if frontier and retrospective:
            parent = path[:-1]
            if parent not in after:
                after[parent] = _policy(tree, parent, *rule)[0]
            correction = log(after[parent][path[-1]]) - target
        merged = fsum([weight, correction, log(copies)])
        gain = tree[path].value
        if not frontier:
            rows[path].append((merged, copies, gain))
        prefix = path
        while prefix:
            node = tree[prefix]
            gain = _number(node.reward + node.discount * gain)
            prefix = prefix[:-1]
            rows[prefix].append((merged, copies, gain))
        paths[path] = _Path(copies, weight, correction, gain)
    return paths, rows


def _backup(node, rows, simple):
    """Compute both ESS measures, then add this batch to the history once."""
    logs, copies, gains = zip(*rows, strict=True)
    w = _prob(logs)
    estimate = fsum(p * x for p, x in zip(w, gains, strict=True))
    ess = 1 / fsum(p * p for p in w)
    raw = 1 / fsum(p * p / n for p, n in zip(w, copies, strict=True))
    mass = sum(copies) if simple else ess
    node.mass += mass
    node.value = _number(node.value + (estimate - node.value) * (mass / node.mass))
    return Update(estimate, raw, ess, mass, node.value)


def pmcts(
    model,
    state,
    *,
    particles,
    iterations,
    rng,
    eta=1.5,
    c_visit=50,
    c_scale=0.1,
    mode="pmcts",
    model_rng=None,
    trace=False,
):
    """Search a deterministic tree. Return the training policy and the visited-action decision."""
    if any(type(k) is not int or k < 1 for k in (particles, iterations)):
        raise ValueError("positive integer particle and iteration counts required")
    if mode not in ("simple", "sis", "pmcts"):
        raise ValueError("unknown search rule")
    rule = _number(c_visit), _number(c_scale)
    eta = _number(eta)
    if eta <= 0 or min(rule) <= 0:
        raise ValueError("expected positive temperature and policy coefficients")
    simple = mode == "simple"
    tree = {(): _node(model, state)}
    rounds, traces = [], []
    for _ in range(iterations):
        cache = {}
        draws = Counter(
            _select(tree, cache, rng, 1 if simple else eta, rule)
            for _ in range(particles)
        )
        steps, calls = _expand(model, tree, draws, simple, model_rng)
        paths, rows = _returns(tree, draws, mode == "pmcts", rule)
        updates = {k: _backup(tree[k], v, simple) for k, v in rows.items()}
        rounds.append(
            Batch(
                steps,
                calls,
                sum(len(d.path) * n for d, n in draws.items()),
                max(map(len, paths)),
                len(paths),
                len({p[0] for p in paths}),
                updates[()],
            )
        )
        if trace:
            traces.append(Trace(paths, updates))
    policy, q = _policy(tree, (), *rule)
    seen = [i for i, x in enumerate(q) if x is not None]
    total = fsum(policy[i] for i in seen)
    acting = tuple(p / total if q[a] is not None else 0 for a, p in enumerate(policy))
    value = fsum(acting[i] * q[i] for i in seen)
    cost = Cost(
        sum(b.transitions for b in rounds),
        1 + sum(b.predictions for b in rounds),
        sum(b.selections for b in rounds),
        len(tree),
    )
    return Result(
        policy,
        acting,
        acting.index(max(acting)),
        value,
        q,
        cost,
        tuple(rounds),
        tuple(traces),
    )
