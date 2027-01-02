"""Adapt existing planners to a common call budget. No outcomes enter the inputs."""

import math
import sys
from pathlib import Path
from random import Random
from time import perf_counter_ns
from typing import NamedTuple

from tasks import ACTIONS, SCALE, best, require, solve

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / p) for p in ("twice", "paths")]
try:
    import pmcts
    import twice
finally:
    del sys.path[:2]


TREES = {
    "Tracking": ("T4", "T16"),
    "Regularized": ("R4", "R16"),
    "UCT": ("U16", "V16"),
    "PUCT": ("P16", "Q16"),
    "Redraw": ("W4", "W16"),
    "Maximum": ("M4", "M16"),
}
FIXED = tuple(m for pair in TREES.values() for m in pair) + ("Flat",)
K = ("K0.25", "K1")
WORKER = FIXED[:-1] + K
VARIANTS = {
    "Recursive": K,
    "Particle": ("N10", "I5"),
    "Twice": ("A10", "A2"),
    "Normalized": ("B10", "B2"),
}


def challengers(budget):
    return {k: v for k, v in VARIANTS.items() if k != "Normalized" or budget == 390}


def python_methods(budget):
    methods = ("Direct", "Flat", "Solve", "N10", "I5", "A10", "A2", "Aoff", "Inner")
    return methods + (("B10", "B2", "Boff", "InnerB") if budget == 390 else ())


class Decision(NamedTuple):
    method: str
    action: int
    steps: int
    predictions: int
    ns: int
    depth: int
    value: float
    seen: int
    padding: int
    parents: int = 0
    retained: float = -1
    counts: tuple = ()
    policy: tuple = ()
    eligible: int = -1
    particles: int = 0
    batches: int = 0
    distinct: int = 0
    ess: float = 0
    combined: float = 0

    @property
    def menu(self):
        return self.seen if self.eligible < 0 else self.eligible

    def validate(self, budget, n):
        require(
            all(
                type(v) is int and v >= 0
                for v in (
                    self.steps,
                    self.predictions,
                    self.ns,
                    self.depth,
                    self.seen,
                    self.padding,
                    self.parents,
                    self.particles,
                    self.batches,
                    self.distinct,
                )
            )
            and type(self.eligible) is int
            and -1 <= self.eligible < 64
            and all(math.isfinite(x) for x in (self.ess, self.combined, self.retained)),
            "invalid measurement",
        )
        require(
            type(self.action) is int
            and self.action in ACTIONS
            and self.ns > 0
            and math.isfinite(self.value)
            and 0 <= self.seen < 64,
            "action, clock, mask, or value",
        )
        x = self.method
        cost = (self.steps, self.predictions)
        if x == "Direct":
            require(cost == (0, 1) and self.seen == self.depth == 0, "direct")
        elif x == "Solve":
            require(
                cost == ((n - 1) * 6, 0) and self.seen == 63 and self.depth == 5,
                "solve",
            )
        else:
            require(
                cost == (budget, budget + 1)
                and self.menu >> self.action & 1
                and 0 < self.menu < 64
                and not (self.menu & ~self.seen)
                and 1 <= self.depth <= budget,
                "wrong cost or unvisited action",
            )
        require(
            0 <= self.padding <= self.steps
            and (self.retained == -1 or 0 < self.retained <= 1),
            "padding or diversity",
        )
        require((self.depth > 5) == (self.padding > 0), "depth vs padding")
        if self.retained > 0:
            require(
                0 < self.batches <= self.distinct <= self.particles <= budget
                and self.batches - 1e-9 <= self.ess <= self.particles + 1e-9
                and 0 <= self.combined <= self.ess + 1e-9,
                "particle diagnostics",
            )
        if self.policy:
            require(
                len(self.policy) == 6
                and all(math.isfinite(p) and p >= 0 for p in self.policy)
                and abs(math.fsum(self.policy) - 1) < 1e-6,
                "policy",
            )
        if x in WORKER:
            require(
                len(self.counts) == 6
                and sum(self.counts) == budget
                and all(type(k) is int and k >= 0 for k in self.counts)
                and len(self.policy) == 6
                and self.seen == mask(self.counts),
                "root counts",
            )
            if x not in K:
                require(
                    self.seen.bit_count() == (4 if x.endswith("4") else 6), "root width"
                )
        elif x in ("N10", "I5"):
            require(
                self.retained > 0 and self.depth <= (budget // 10 if x == "N10" else 5),
                "particle depth",
            )
        elif x.startswith(("A", "B", "Inner")):
            require(
                self.depth == 5 and self.padding == 0 and self.retained > 0,
                "five steps",
            )
            if x.startswith("Inner"):
                require(
                    self.parents == 2 * (13 if x == "InnerB" else budget // 5),
                    "inner parents",
                )
            else:
                parents = (8 if x.startswith("B") else (budget - 6) // 8) * 4
                require(
                    self.parents == (0 if x.endswith("off") else parents)
                    and self.seen.bit_count() == 4,
                    "outer parents or menu",
                )
        elif x == "Flat":
            require(
                self.depth == 5 and self.padding == 0 and self.seen == 63, "flat costs"
            )


def mask(weights):
    return sum(1 << a for a, w in enumerate(weights) if w)


def flat(table, budget, rng):
    """All trials reach the terminal reward. Ignore the value estimates."""
    table.predict(0)
    order = list(ACTIONS)
    rng.shuffle(order)
    pay = [0.0] * 6
    counts = [0] * 6
    for i in range(budget // 5):
        first = order[i % 6]
        a = first
        s = 0
        for t in range(5):
            r, _, s = table.step(s, a, None)
            prior, _ = table.predict(s)
            pay[first] += r
            if t < 4:
                a = rng.choices(ACTIONS, prior)[0]
        counts[first] += 1
    means = [z / k for z, k in zip(pay, counts, strict=True)]
    return best(means), max(means)


def histories(z):
    """Rebuild distinct action histories before each draw of parents."""
    distinct = 0
    paths = []
    for d, trace in zip(z.depths, z.trace, strict=True):
        if d.depth == 1:
            paths = [()] * d.particles
        updated = [p + (a,) for p, a in zip(paths, trace.actions, strict=True)]
        distinct += len(set(updated))
        paths = [updated[i] for i in trace.parents]
    return {
        "particles": z.cost.mutations,
        "batches": len(z.depths),
        "distinct": distinct,
        "ess": math.fsum(d.ess for d in z.depths),
    }


def run_python(table, rows, method, budget, seed):
    table.reset()
    rng = Random(seed)
    depth = 5
    parents = 0
    retained = -1
    eligible = -1
    diagnostics = {}
    start = perf_counter_ns()
    if method == "Direct":
        weights, value = table.predict(0)
        action = best(weights)
        depth = 0
    elif method == "Solve":
        q = solve(rows)[0]
        action = best(q)
        value = q[action] / SCALE
        elapsed = perf_counter_ns() - start
        return Decision(
            method, action, 6 * (len(rows) - 1), 0, elapsed, 5, value, 63, 0
        )
    elif method == "Flat":
        action, value = flat(table, budget, rng)
    elif method in ("N10", "I5"):
        k = 10 if method == "N10" else budget // 5
        z = pmcts.pmcts(table, 0, particles=k, iterations=budget // k, rng=rng)
        action, value = z.action, z.value
        elapsed = perf_counter_ns() - start
        depth = max(r.depth for r in z.rounds)
        diagnostics = {
            "particles": budget,
            "batches": len(z.rounds),
            "distinct": sum(r.distinct for r in z.rounds),
            "ess": math.fsum(r.root.particle_ess for r in z.rounds),
            "combined": math.fsum(r.root.ess for r in z.rounds),
        }
        retained = diagnostics["distinct"] / budget
    else:
        require(method in python_methods(budget), "invalid method")
        beta = 2 if method.endswith("2") else 10
        norm = method.startswith("B") or method == "InnerB"
        common = {
            "rng": rng,
            "trace": True,
            "period": 9 if method.endswith("off") else 2,
            "correction": "normalized" if norm else "unnormalized",
            "search_beta": beta,
            "root_beta": beta * 10,
        }
        if method.startswith("Inner"):
            z = twice.smcts(
                table, 0, particles=13 if norm else budget // 5, depth=5, **common
            )
        else:
            z = twice.tsmcts(
                table,
                0,
                particles=8 if norm else (budget - 6) // 8,
                depth=8,
                candidates=4,
                **common,
            )
        action, value = z.action, z.value
        elapsed = perf_counter_ns() - start
        eligible = mask(x is not None for x in z.q)
        depth = z.cost.max_path
        parents = z.cost.parent_draws
        diagnostics = histories(z)
        end = 5 if method.startswith("Inner") else 4
        last = [v for v in z.depths if v.depth == end]
        retained = sum(v.before_ids for v in last) / sum(v.particles for v in last)
    if method in ("Direct", "Flat"):
        elapsed = perf_counter_ns() - start
    else:
        require(
            (z.cost.transitions, z.cost.predictions) == (table.steps, table.calls),
            "callback counts",
        )
    return Decision(
        method,
        action,
        table.steps,
        table.calls,
        elapsed,
        depth,
        value,
        table.mask,
        table.padded,
        parents,
        retained,
        eligible=eligible,
        **diagnostics,
    )


def request(key, table, budget, seed, methods):
    heading = f"{key} 6 {len(table.edges)} {budget} {seed} {','.join(methods)}"
    return "\n".join((heading, *table.export(), ""))


def parse_row(key, method, line):
    fields = line.split("\t")
    require(len(fields) == 11 and fields[:2] == [key, method], "worker line")
    _, _, a, t, p, ns, depth, value, counts, policy, padding = fields
    counts = tuple(map(int, counts.split(",")))
    policy = tuple(map(float, policy.split(",")))
    return Decision(
        method,
        int(a),
        int(t),
        int(p),
        int(ns),
        int(depth),
        float(value),
        mask(counts),
        int(padding),
        counts=counts,
        policy=policy,
    )
