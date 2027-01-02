"""Optional cross-check against a trusted segments executable. Keep no traces."""

import argparse
import math
import subprocess
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import NamedTuple

from control import GAINS, critic, first, grid, probes, regret, tail, weighted_mode
from review import verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from segments.oracle import Case, allocate, odd, solve
finally:
    sys.path.pop(0)


METHODS = "K0.25", "K1", "T16", "R16", "M16"


def require(ok, case):
    if not ok:
        raise ArithmeticError(case)


class Setting(NamedTuple):
    m: int
    design: str
    x: F
    b: F
    exact: bool
    n: int
    key: int = 0


def settings():
    # A two-credit subtree starts at address 1 or 3, counting from the root.
    small = Setting(2, "Uniform", F(1, 8), GAINS[0], True, 2)
    yield small
    for pair in product((0, 1), repeat=2):
        key = next(
            k
            for k in range(65536)
            if tuple(odd(k, slot) // 65536 for slot in (1, 3)) == pair
        )
        yield small._replace(n=4, key=key)
    key = next(k for k in range(65536) if allocate((5, 3), 2, odd(k, 0)) == [1, 1])
    yield Setting(2, "Mass", F(-1, 2), GAINS[0], True, 2, key)
    for m in (8, 16, 32):
        for design, i, b, exact, n in product(
            ("Uniform", "Warp", "Mass"),
            (-7, -3, 3, 7),
            GAINS,
            (False, True),
            (m, 2 * m, m * (m + 1)),
        ):
            yield Setting(m, design, F(i, 8), b, exact, n)


def table(t):
    points, weights = grid(t.m, t.design)
    actions = tuple(zip(points, weights, strict=True))
    root = [(w, i, -float(u * u)) for i, (u, w) in enumerate(actions, 1)]
    rows = [(0, 0, root)]
    last = t.m + 1
    for u in points:
        y = t.x + u
        edges = [(w, last, -float(tail(y, v, t.b))) for v, w in actions]
        rows.append((0, -float(critic(y, t.b, t.exact)), edges))
    return [*rows, (0, 0, [(1, last, 0)] * t.m)]


def check_k(t, rows, c, a, counts, policy, value, depth, padding):
    ref = solve(Case("control", t.n, t.key, c, rows))
    require((counts, depth, padding) == (ref[0], ref[3], ref[4]), t)
    require(abs(value - float(ref[2])) < 1e-9, t)
    require(
        all(abs(p - float(q)) < 1e-9 for p, q in zip(policy, ref[1], strict=True)), t
    )
    require(all((k > 0) == (p > 0) for k, p in zip(counts, policy, strict=True)), t)
    require(max(policy) == policy[a], t)
    points, weights = grid(t.m, t.design)
    if counts == [1] * t.m:
        costs = tuple(u * u + critic(t.x + u, t.b, t.exact) for u in points)
        ratio = [p / w for p, w in zip(policy, weights, strict=True)]
        require(costs[ratio.index(max(ratio))] == min(costs), t)
        if t.design == "Mass":
            require(t.m == 2 and a == weighted_mode(costs, weights, t.n, F(c)), t)
        else:
            require(costs[a] == min(costs), t)
    if t.m == 2 and t.n == 4:
        pair = tuple(points[odd(t.key, i) // 65536] for i in (1, 3))
        scores = dict(probes())[pair]
        require(scores[a] == min(scores), t)


def validate(t, rows, scores, method, tokens):
    action, n, predictions, _, depth = map(int, tokens[:5])
    value = float(tokens[5])
    counts = list(map(int, tokens[6].split(",")))
    policy = list(map(float, tokens[7].split(",")))
    padding = int(tokens[8])
    require((n, predictions, len(counts), len(policy)) == (t.n, t.n + 1, t.m, t.m), t)
    require(min(counts) >= 0 and sum(counts) == n and 0 <= action < t.m, t)
    require(counts[action] and 0 <= padding <= n and 1 <= depth <= n, t)
    second = n - sum(k > 0 for k in counts) - padding
    require(0 <= second <= t.m**2 and (depth >= 2) == (second > 0), t)
    require((depth > 2) == (padding > 0) and math.isfinite(value), t)
    require(min(policy) >= 0 and abs(math.fsum(policy) - 1) < 1e-6, t)
    a, e, d, g = scores[action]
    points, _ = grid(t.m, t.design)
    u = points[action]
    v = min(points, key=lambda v: tail(t.x + u, v, t.b))
    optimum = t.x * t.x * first(t.b)
    require(min(a, e, d, g) >= 0 and d >= a, t)
    require(optimum + a + e == u * u + critic(t.x + u, t.b, True), t)
    require(optimum + d + g == u * u + tail(t.x + u, v, t.b), t)
    if method.startswith("K"):
        check_k(
            t, rows, float(method[1:]), action, counts, policy, value, depth, padding
        )


def audit(program):
    verify()
    verify("worker.sha256")
    with subprocess.Popen(
        [program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as worker:
        for i, t in enumerate(settings(), 1):
            rows = table(t)
            scores = regret(t.x, t.b, grid(t.m, t.design)[0])
            text = Case("control", t.n, t.key, 1, rows).text(i)
            header, body = text.split("\n", 1)
            worker.stdin.write(
                header.rsplit(" ", 1)[0] + " " + ",".join(METHODS) + "\n" + body
            )
            worker.stdin.flush()
            for method in METHODS:
                key, name, *tokens = worker.stdout.readline().split()
                require((key, name, len(tokens)) == (str(i), method, 9), t)
                validate(t, rows, scores, method, tokens)
        worker.stdin.close()
        require(not worker.stdout.read() and worker.wait() == 0, "worker")
    print(f"Verified {i} control fixtures × {len(METHODS)} methods")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path, required=True)
    audit(cli.parse_args().worker.resolve(strict=True))
