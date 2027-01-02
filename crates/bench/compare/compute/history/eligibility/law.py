"""Exact task expectations. Use policy iteration and check the Bellman residual."""

import math
from functools import cache

from design import TOL, mean, require, slots

STATES = (16, 13)
START = (0, 6)
DEMAND = (0,) * 2 + (1,) * 5 + (2,) * 7 + (3,) * 4 + (4,) * 2


def branch(task, s, a, ticket):
    if task:
        demand = DEMAND[ticket]
        sold = min(s + a, demand)
        left = s + a - sold
        cost = 0.55 * a + 0.15 * left + 0.3 * (demand - sold) + (0.2 if a else 0.0)
        return left, round(100 * (sold - cost))
    dx, dy = ((-1, 0), (0, 1), (1, 0), (0, -1))[(a + ticket - 1) % 4]
    y, x = divmod(s, 4)
    nxt = (y + dy) * 4 + x + dx if 0 <= y + dy < 4 and 0 <= x + dx < 4 else s
    return nxt, 100 * int(nxt == 15)


@cache
def outcomes(task):
    return tuple(
        tuple(
            tuple(branch(task, s, a, u) for u in range(20 if task else 3))
            for a in range(slots(task, s))
        )
        for s in range(STATES[task])
    )


@cache
def rows(task):
    n = STATES[task]

    def action(draws):
        probs = [0] * n
        reward = 0
        for nxt, r in draws:
            probs[nxt] += 1
            reward += r
        return tuple(
            [0.99 * j / len(draws) for j in probs] + [reward / (100 * len(draws))]
        )

    return [[action(draws) for draws in menu] for menu in outcomes(task)]


def solve(operator):
    n = len(operator)
    matrix = [
        [int(i == j) - row[j] for j in range(n)] + [row[-1]]
        for i, row in enumerate(operator)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(matrix[i][col]))
        matrix[pivot], matrix[col] = matrix[col], matrix[pivot]
        x = matrix[col]
        require(abs(x[col]) > 1e-12, "singular system")
        for row in matrix[col + 1 :]:
            if row[col]:
                factor = row[col] / x[col]
                for j in range(col + 1, n + 1):
                    row[j] -= factor * x[j]
    v = [0.0] * n
    for i in reversed(range(n)):
        row = matrix[i]
        v[i] = (row[n] - math.fsum(row[j] * v[j] for j in range(i + 1, n))) / row[i]
    return tuple(v)


def apply(row, v):
    return math.fsum([row[-1], *(a * b for a, b in zip(row[:-1], v, strict=True))])


@cache
def value(task, policy):
    operator = []
    for s, choices in enumerate(rows(task)):
        if not choices:
            operator.append([0.0] * (STATES[task] + 1))
        elif policy is None:
            operator.append([mean(col) for col in zip(*choices, strict=True)])
        else:
            require(0 <= policy[s] < len(choices), "illegal choice")
            operator.append(choices[policy[s]])
    v = solve(operator)
    require(
        max(abs(apply(row, v) - x) for row, x in zip(operator, v, strict=True)) < 1e-11,
        "policy residual",
    )
    return v


@cache
def optimum(task):
    v = value(task, None)
    for _ in range(128):
        q = [[apply(row, v) for row in menu] for menu in rows(task)]
        if (
            max(abs(max(menu, default=0.0) - x) for menu, x in zip(q, v, strict=True))
            < 1e-11
        ):
            start = START[task]
            amount = v[start] - value(task, None)[start]
            require(amount > 0, "empty opportunity")
            return v, q, amount
        policy = tuple(menu.index(max(menu)) if menu else -1 for menu in q)
        v = value(task, policy)
    raise ValueError("policy iteration failed")


def gap(values):
    a, b = sorted(values, reverse=True)[:2]
    return a - b


def score(case, values):
    task = case.task
    optimal, q, _ = optimum(task)
    policy = [-1] * len(case.menu)
    regrets, errors = [], []
    pos = 0
    for s, row in enumerate(case.menu):
        if not row:
            continue
        scores = values[pos : pos + len(row)]
        pos += len(row)
        action = row[scores.index(max(scores))]
        policy[s] = action
        regrets.append(optimal[s] - q[s][action])
        if len(row) > 1:
            errors.append(abs(gap(q[s]) - gap(scores)))
    require(pos == len(values), "prediction count")
    v = value(task, tuple(policy))
    start = START[task]
    return (
        v[start],
        optimal[start] - v[start],
        mean([x for x, a in zip(v, policy, strict=True) if a >= 0]),
        mean(regrets),
        mean([r <= TOL for r in regrets]),
        mean(errors),
    )
