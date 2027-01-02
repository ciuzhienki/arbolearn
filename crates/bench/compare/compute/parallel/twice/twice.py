"""Finite-action, scalar CPU reference for Algorithms 1 to 3 of Oren et al."""

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate
from typing import NamedTuple


class Model(NamedTuple):
    """Supply `predict(state)` and `step(state, action, rng)`. See `README.md`."""

    predict: Callable
    step: Callable


@dataclass
class Cost:
    root_steps: int = 0
    mutations: int = 0
    extra_steps: int = 0
    predictions: int = 0
    policy_draws: int = 0
    parent_draws: int = 0
    noise_draws: int = 0
    model_draws: int = 0
    selections: int = 0
    ancestor_updates: int = 0
    root_updates: int = 0
    # Longest simulated path, including an outer transition and any absorbing steps.
    max_path: int = 0

    @property
    def transitions(self):
        return self.root_steps + self.mutations + self.extra_steps


class Depth(NamedTuple):
    stage: int
    arm: int | None
    depth: int
    particles: int
    selected: bool
    ess: float
    before_ids: int
    after_ids: int
    before_actions: int
    after_actions: int


class Trace(NamedTuple):
    """One generation before selection, followed by the parent indices."""

    root_actions: tuple
    actions: tuple
    origins: tuple
    prefix: tuple
    returns: tuple
    log_weights: tuple
    estimates: tuple
    parents: tuple
    next_origins: tuple


class Round(NamedTuple):
    """All columns preceding survivors are aligned with the active actions."""

    active: tuple
    particles: int
    values: tuple
    counts: tuple
    estimates: tuple
    survivors: tuple


class Result(NamedTuple):
    policy: tuple
    value: float
    q: tuple
    cost: Cost
    depths: tuple
    rounds: tuple
    trace: tuple

    @property
    def action(self):
        return max(range(len(self.policy)), key=self.policy.__getitem__)


class _Node(NamedTuple):
    state: object
    prior: tuple
    value: float


class _Path(NamedTuple):
    node: _Node
    origin: int
    prefix: float = 0.0
    discount: float = 1.0
    weight: float = 0.0

    @property
    def estimate(self):
        return _finite(self.prefix + self.discount * self.node.value)


def _finite(x):
    if not math.isfinite(x):
        raise ValueError("nonfinite value")
    return x


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")
    return n


def _uniform(rng):
    u = rng.random()
    if not 0 <= u < 1:
        raise ValueError("draw outside [0, 1)")
    return u


def _draw(rng, probabilities):
    u = _uniform(rng)
    total = 0.0
    for i, p in enumerate(probabilities):
        if p > 0:
            last = i
            total += p
            if u < total:
                return i
    return last  # The total can round slightly below one.


def _parents(rng, weights):
    cdf = tuple(accumulate(weights))
    last = max(i for i, w in enumerate(weights) if w > 0)
    return tuple(bisect_right(cdf, _uniform(rng), hi=last) for _ in weights)


def _softmax(scores):
    peak = max(scores)
    scaled = [math.exp(z - peak) for z in scores]
    total = math.fsum(scaled)
    return tuple(w / total for w in scaled)


def _read(prior, q, beta):
    actions = [i for i, x in enumerate(q) if x is not None]
    peak = max(q[a] for a in actions)
    p = _softmax([math.log(prior[a]) + _finite(beta * (q[a] - peak)) for a in actions])
    policy = [0.0] * len(prior)
    for a, w in zip(actions, p, strict=True):
        policy[a] = w
    return tuple(policy), math.fsum(q[a] * policy[a] for a in actions), tuple(q)


class _Source(NamedTuple):
    random: Callable


class _Run:
    def __init__(
        self,
        model,
        rng,
        *,
        period=4,
        search_beta=10.0,
        root_beta=100.0,
        correction="normalized",
        model_rng=None,
        trace=False,
    ):
        if correction not in ("normalized", "unnormalized"):
            raise ValueError("unknown correction")
        if min(_finite(search_beta), _finite(root_beta)) < 0:
            raise ValueError("negative inverse temperature")
        self.model, self.rng = model, rng
        self.model_rng = rng if model_rng is None else model_rng
        self.period = _positive(period)
        self.beta, self.root_beta = search_beta, root_beta
        self.normalized = correction == "normalized"
        self.cost = Cost()
        self.source = _Source(self.random)
        self.depths = []
        self.trace = [] if trace else None

    def random(self):
        """The transition callback's source of randomness."""

        self.cost.model_draws += 1
        return _uniform(self.model_rng)

    def predict(self, state):
        self.cost.predictions += 1
        p, v = self.model.predict(state)
        p = tuple(p)
        if not p or any(_finite(x) < 0 for x in p):
            raise ValueError("invalid prior")
        z = math.fsum(p)
        if not math.isclose(z, 1.0, rel_tol=1e-12):
            raise ValueError("prior must sum to one")
        return _Node(state, tuple(x / z for x in p), _finite(v))

    def step(self, node, action):
        r, d, child = self.model.step(node.state, action, self.source)
        if not 0 <= d <= 1:
            raise ValueError("invalid discount")
        return _finite(r), d, self.predict(child)

    def mutate(self, path):
        prior = path.node.prior
        a = _draw(self.rng, prior)
        self.cost.policy_draws += 1
        r, d, child = self.step(path.node, a)
        self.cost.mutations += 1
        q = _finite(r + d * child.value)
        if self.normalized:
            # Reusing a sampled reward can tilt stochastic outcomes even after normalizing over all actions.
            scores = {a: q}
            for b, p in enumerate(prior):
                if b != a and p > 0:
                    reward, discount, sibling = self.step(path.node, b)
                    self.cost.extra_steps += 1
                    scores[b] = _finite(reward + discount * sibling.value)
            peak = max(scores.values())
            shifted = {b: _finite(self.beta * (v - peak)) for b, v in scores.items()}
            z = math.fsum(prior[b] * math.exp(x) for b, x in shifted.items())
            ratio = shifted[a] - math.log(z)
        else:
            ratio = self.beta * q
        return a, _Path(
            child,
            path.origin,
            _finite(path.prefix + path.discount * r),
            path.discount * d,
            _finite(path.weight + ratio),
        )

    def filter(self, node, particles, depth, *, stage=0, arm=None, trajectory=False):
        paths = [_Path(node, i) for i in range(particles)]
        estimates = [0.0] * particles
        self.cost.max_path = max(self.cost.max_path, depth + int(arm is not None))
        for t in range(1, depth + 1):
            actions, paths = zip(*(self.mutate(path) for path in paths), strict=True)
            if t == 1:
                roots = actions
            groups = defaultdict(list)
            for path in paths:
                groups[path.origin].append(path)
            if not trajectory:
                # Normalize locally even if this family has numerically zero global weight.
                for j, family in groups.items():
                    weights = _softmax([p.weight for p in family])
                    q = math.fsum(
                        p.estimate * w for p, w in zip(family, weights, strict=True)
                    )
                    estimates[j] = _finite(((t - 1) * estimates[j] + q) / t)
                    self.cost.ancestor_updates += 1

            weights = _softmax([p.weight for p in paths])
            # Include the final draw prescribed by the algorithms, even after the last estimate.
            select = t % self.period == 0
            if select:
                parents = _parents(self.rng, weights)
                self.cost.selections += 1
                self.cost.parent_draws += particles
                after = tuple(paths[i]._replace(weight=0.0) for i in parents)
            else:
                parents = tuple(range(particles))
                after = paths

            origins = tuple(p.origin for p in after)
            self.depths.append(
                Depth(
                    stage,
                    arm,
                    t,
                    particles,
                    select,
                    1 / math.fsum(w * w for w in weights),
                    len(groups),
                    len(set(origins)),
                    len({roots[j] for j in groups}),
                    len({roots[j] for j in origins}),
                )
            )
            if self.trace is not None:
                self.trace.append(
                    Trace(
                        roots,
                        actions,
                        tuple(p.origin for p in paths),
                        tuple(p.prefix for p in paths),
                        tuple(p.estimate for p in paths),
                        tuple(p.weight for p in paths),
                        () if trajectory else tuple(estimates),
                        parents,
                        origins,
                    )
                )
            paths = after

        if trajectory:
            weights = _softmax([p.weight for p in paths])
            policy = [0.0] * len(node.prior)
            for path, w in zip(paths, weights, strict=True):
                policy[roots[path.origin]] += w
            proxy = math.fsum(
                p.estimate * w for p, w in zip(paths, weights, strict=True)
            )
            return tuple(policy), proxy, (None,) * len(policy)

        by_action = defaultdict(list)
        for a, value in zip(roots, estimates, strict=True):
            by_action[a].append(value)
        q = [None] * len(node.prior)
        for a, values in by_action.items():
            q[a] = math.fsum(values) / len(values)
        return _read(node.prior, q, self.root_beta)

    def result(self, output, rounds=()):
        return Result(
            *output,
            self.cost,
            tuple(self.depths),
            tuple(rounds),
            tuple(self.trace or ()),
        )


def smcts(model, state, *, particles, depth, rng, **options):
    """Estimate values for initial particle identities, then improve the root policy."""

    run = _Run(model, rng, **options)
    output = run.filter(run.predict(state), _positive(particles), _positive(depth))
    return run.result(output)


def rl_smc(model, state, *, particles, depth, rng, **options):
    """Read the final weighted trajectory law. The scalar is a diagnostic return."""

    run = _Run(model, rng, **options)
    output = run.filter(
        run.predict(state), _positive(particles), _positive(depth), trajectory=True
    )
    return run.result(output)


def tsmcts(model, state, *, particles, depth, candidates, rng, gumbels=None, **options):
    """Run fresh action-conditional searches at every halving stage."""

    m = _positive(candidates)
    stages = m.bit_length() - 1
    if (
        m < 2
        or m != 1 << stages
        or _positive(particles) % m
        or _positive(depth) % stages
    ):
        raise ValueError("incompatible halving budget")
    run = _Run(model, rng, **options)
    root = run.predict(state)
    support = [a for a, p in enumerate(root.prior) if p > 0]
    if m > len(support):
        raise ValueError("too few supported actions")
    if gumbels is None:
        gumbels = [0.0] * len(root.prior)
        for a in support:
            gumbels[a] = -math.log(-math.log(_uniform(rng) or 2**-54))
            run.cost.noise_draws += 1
    elif len(gumbels) != len(root.prior):
        raise ValueError("one noise value per action required")
    scores = {a: _finite(math.log(root.prior[a]) + gumbels[a]) for a in support}
    active = tuple(sorted(support, key=lambda a: (-scores[a], a))[:m])
    counts = [0] * len(root.prior)
    sums = [0.0] * len(root.prior)
    q = [None] * len(root.prior)
    rounds = []
    for i in range(1, stages + 1):
        width = particles // len(active)
        values = []
        for a in active:
            r, d, child = run.step(root, a)
            run.cost.root_steps += 1
            _, v, _ = run.filter(child, width, depth // stages, stage=i, arm=a)
            value = _finite(r + d * v)
            values.append(value)
            counts[a] += width
            sums[a] = _finite(sums[a] + width * value)
            q[a] = sums[a] / counts[a]
            run.cost.root_updates += 1

        def rank(a):
            return -_finite(scores[a] + run.root_beta * q[a]), a

        survivors = tuple(sorted(active, key=rank)[: len(active) // 2])
        rounds.append(
            Round(
                active,
                width,
                tuple(values),
                tuple(counts[a] for a in active),
                tuple(q[a] for a in active),
                survivors,
            )
        )
        active = survivors
    return run.result(_read(root.prior, q, run.root_beta), rounds)
