"""Compare search methods. The labels are computed separately after collection."""

import sys
from math import fsum, isclose
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

from plant import GAMMA, Integral, Model, edge, require, ticket, uniform
from two import root_key, two

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paths"))
try:
    from pmcts import pmcts
finally:
    sys.path.pop(0)

RUST = tuple(a + "16" for a in "TUVPQRWM")
FLAT = ("Flat3", "Flat9", "Menu3", "Menu9")
CHEAP = ("Mean", "One")
PARTICLE = {f"PM{n}x{s}": (n, s) for n in (6, 18) for s in (1, 16)}
INNER = {f"{m}{s}": (m, s) for m in ("Keep", "Raw", "Center", "Z") for s in (1, 16)}
CONTROL = RUST + FLAT + ("Keep1", "Keep16")
GROUPS = {
    "Control": CONTROL,
    "Particle": tuple(PARTICLE),
    "Two": ("Raw1", "Raw16", "Center1", "Center16"),
}
PYTHON = FLAT + tuple(PARTICLE) + tuple(INNER)
FRESH = tuple("Fresh" + m for m in (*FLAT[:2], *INNER))


class Play(NamedTuple):
    action: int
    tried: int
    calls: int
    rows: int
    gaussians: int
    uniforms: int
    depth: int
    lengths: int
    details: tuple
    elapsed: int


def aliases(c):
    if c.critic:
        return {}
    return {
        m: m.replace("Center", "Raw")
        for m in (*PYTHON, *(FRESH if c.noisy else ()))
        if "Center" in m
    }


def mask(values):
    return sum(1 << i for i, v in enumerate(values) if v)


class Stream:
    def __init__(self, key):
        self.key = key
        self.count = 0

    def random(self):
        self.count += 1
        return uniform(ticket(self.key, 4, 0, 0, self.count))


def particle(model, root, budget, n, scale):
    rng = Stream(root.key)
    r = pmcts(
        model, root, particles=n, iterations=budget // n, rng=rng, c_scale=0.1 * scale
    )
    require(
        (model.calls, model.rows, rng.count) == r.cost[:3]
        and rng.count == model.lengths
        and sum(b.distinct for b in r.rounds) == r.cost.nodes - 1,
        "particle ledger",
    )
    details = (
        r.cost.nodes - 1,
        sum(b.roots for b in r.rounds),
        fsum(b.root.particle_ess for b in r.rounds),
        fsum(b.root.ess for b in r.rounds),
    )
    tried = mask(x is not None for x in r.q)
    return (
        r.action,
        tried,
        rng.count,
        max(b.depth for b in r.rounds),
        model.lengths,
        details,
    )


def flat(model, root, budget, depth, menus, fresh):
    slots = budget // depth
    order = sorted(range(4), key=lambda a: uniform(ticket(root.key, 5, a)))
    q, counts, visited = [], [], set()
    for arm in range(4):
        count = slots // 4 + int(arm in order[: slots % 4])
        values = []
        for visit in range(count):
            k = root_key(root.key, arm, visit, fresh)
            r, state = model.advance(root.state, root.actions[arm], k)
            discount = GAMMA
            for t in range(1, depth):
                draw = ticket(root.key, 6, arm, t, visit)
                k = edge(k, int(4 * uniform(draw))) if menus else draw
                u = model.sample(state, k)
                reward, state = model.advance(state, u, k)
                r += discount * reward
                discount *= GAMMA
            visited.add(k)
            values.append(r + discount * state.value)
        q.append(fsum(values) / count)
        counts.append(count)
    other = 4 + int(menus) * (depth - 1) * slots
    return (
        q.index(max(q)),
        15,
        other,
        depth,
        slots * depth * (depth + 1) // 2,
        (*counts, len(visited)),
    )


def run(model, key, budget, method):
    state = model.start()
    if method == "Mean":
        return -1, 0, 0, 0, 0, ()
    root = model.menu(state, key)
    if method == "One":
        q = []
        for i, u in enumerate(root.actions):
            r, child = model.advance(state, u, edge(key, i))
            q.append(r + GAMMA * child.value)
        return q.index(max(q)), 15, 0, 1, 4, ()
    if method in PARTICLE:
        return particle(model, root, budget, *PARTICLE[method])
    m = method.removeprefix("Fresh")
    fresh = method != m
    if m in FLAT:
        return flat(model, root, budget, int(m[-1]), m.startswith("Menu"), fresh)
    mode, scale = INNER[m]
    action, trace = two(model, root, budget, mode, scale, fresh)
    children = 0 if mode == "Keep" else 2 * sum(x.n for x in trace)
    return (
        action,
        15,
        children,
        9,
        6 + sum(x.n for x in trace) * sum(range(2, 10)),
        tuple(trace),
    )


def python(case, menu, budget, method):
    model = (
        Integral(case) if method.removeprefix("Fresh").startswith("Z") else Model(case)
    )
    start = perf_counter_ns()
    a, seen, uniforms, depth, lengths, details = run(model, case.key, budget, method)
    ns = perf_counter_ns() - start
    require(model.actions == (() if method == "Mean" else menu), "root sample")
    return Play(
        a,
        seen,
        model.calls,
        model.rows,
        model.draws,
        uniforms,
        depth,
        lengths,
        details,
        ns,
    )


def rust(worker, case, root, budget, methods=RUST):
    print(*case, budget, *methods, file=worker.stdin, flush=True)
    for method in methods:
        data = worker.stdout.readline().split()
        require(len(data) == 20 and data[0] == method, "worker framing")
        a, calls, rows, depth, lengths, ns = map(int, data[1:7])
        counts = tuple(map(int, data[7:11]))
        arm = int(data[15])
        reward, child = Model(case).advance(
            root.state, root.actions[arm], edge(case.key, arm)
        )
        expected = (*root.actions, root.actions[arm], child.x, child.y, reward)
        actual = map(float, [*data[11:15], *data[16:]])
        require(
            all(
                isclose(x, y, abs_tol=1e-12, rel_tol=1e-12)
                for x, y in zip(actual, expected, strict=True)
            ),
            "worker pairing",
        )
        yield (
            method,
            Play(a, mask(counts), calls, rows, 4 * rows, 0, depth, lengths, counts, ns),
        )
