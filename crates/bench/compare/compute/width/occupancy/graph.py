"""Reconstruct the draws and solve policy equations independently."""

import math
from functools import cache

from study import BOARDS, BOUND, STATES, Stream, require


@cache
def lake_or_cliff(task):
    board = BOARDS[task]
    live = {
        x: i
        for i, x in enumerate(j for j, tile in enumerate(board) if tile not in "HG")
    }
    cliff = task == "cliff"
    cols = 12 if cliff else math.isqrt(len(board))
    moves = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    if cliff:
        moves.reverse()
    flat = []
    for i in live:
        r, c = divmod(i, cols)
        choices = []
        for dr, dc in moves:
            j = (
                (r + dr) * cols + c + dc
                if 0 <= r + dr < len(board) // cols and 0 <= c + dc < cols
                else i
            )
            if cliff and board[j] == "H":
                choices.append((36, -100))
            else:
                choices.append((live.get(j, -1), -1 if cliff else int(board[j] == "G")))
        for a in range(4):
            flat.append([choices[(a + k) % 4] for k in (-1, 0, 1)])
    return flat


@cache
def inventory(task):
    demand = (4, 11, 20) if task == "stock" else (1, 7, 23)
    return [
        [
            (max(0, s - q), (min(s, q) - 0.45 * a - 0.12 * max(0, s - q)) / 23)
            for q in demand
        ]
        for i in range(24)
        for a in range(24)
        for s in [min(i + a, 23)]
    ]


def kernel(flat, n, weights):
    width = len(flat) // n
    rows = [[] for _ in range(n)]
    for i, (options, probabilities) in enumerate(zip(flat, weights, strict=True)):
        reward = 0.0
        edges = {}
        for p, (j, value) in zip(probabilities, options, strict=True):
            reward += p * value
            if p > 0 and j >= 0:
                edges[j] = edges.get(j, 0.0) + 0.9 * p
        rows[i // width].append((reward, tuple(edges.items())))
    return rows


def draw(task, seed, codes):
    n = STATES[task]
    stream = Stream(seed)
    if task in BOARDS:
        flat = lake_or_cliff(task)
        p = (1 / 3,) * 3
    else:
        flat = inventory(task)
        w = [0.1 + stream.uniform() for _ in range(3)]
        p = tuple(x / sum(w) for x in w)
    # Group code and independent draws by state, action, and batch.
    require(len(codes) == 3 * len(flat), "observation length")
    distributions = [[] for _ in range(4)]
    cdf = p[0] + p[1]
    for i in range(len(flat)):
        pooled = [0, 0, 0]
        for b in range(3):
            counts = [0, 0, 0]
            for _ in range(16):
                x = stream.uniform()
                counts[0 if x < p[0] else 1 if x < cdf else 2] += 1
            require(
                17 * counts[0] + counts[1] == codes[3 * i + b], "observation mismatch"
            )
            distributions[b].append(tuple(x / 16 for x in counts))
            for j in range(3):
                pooled[j] += counts[j]
        distributions[3].append(tuple(x / 48 for x in pooled))
    return [
        kernel(flat, n, [p] * len(flat)),
        *(kernel(flat, n, w) for w in distributions),
    ]


def solve(rows, y):
    # Every policy gives an invertible discounted system with positive pivots.
    n = len(y)
    for k, row in enumerate(rows):
        diag = row.pop(k)
        require(diag > 0, "singular equation")
        for i in range(k + 1, n):
            factor = rows[i].pop(k, 0)
            if not factor:
                continue
            f = factor / diag
            y[i] -= f * y[k]
            for j, v in row.items():
                rows[i][j] = rows[i].get(j, 0.0) - f * v
        row[k] = diag
    for i in range(n - 1, -1, -1):
        diag = rows[i].pop(i)
        y[i] = (y[i] - sum(v * y[j] for j, v in rows[i].items())) / diag
    return y


def evaluate(graph, policy, start=None):
    # Solve values by rows, or transpose the same system to get visit counts.
    n = len(graph)
    require(len(policy) == n, "incomplete policy")
    rows = [{i: 1.0} for i in range(n)]
    rhs = []
    for i, (actions, a) in enumerate(zip(graph, policy, strict=True)):
        require(0 <= a < len(actions), "illegal action")
        reward, edges = actions[a]
        rhs.append(reward if start is None else float(i == start))
        for j, prob in edges:
            r, c = (i, j) if start is None else (j, i)
            rows[r][c] = rows[r].get(c, 0.0) - prob
    y = solve(rows, rhs)
    if start is not None:
        require(min(y) >= -1e-12 and sum(y) <= 10 + 1e-9, "invalid occupancy")
    return y


def utility(option, values):
    r, edges = option
    return r + sum(p * values[s] for s, p in edges)


def table(graph, values):
    return [[utility(opt, values) for opt in row] for row in graph]


def optimal(graph, actions):
    values = evaluate(graph, actions)
    require(
        all(
            abs(max(utility(opt, values) for opt in row) - values[i]) < 1e-9
            for i, row in enumerate(graph)
        ),
        "Bellman residual",
    )
    return values


def reachable(graph, actions, start):
    marked = {start}
    todo = [start]
    while todo:
        i = todo.pop()
        for j, _ in graph[i][actions[i]][1]:
            if j not in marked:
                marked.add(j)
                todo.append(j)
    return sum(1 << i for i in marked)


class Audit:
    def __init__(self, task, seed, record):
        self.start = 36 if task == "cliff" else 0
        codes, best_b, best_c, best, d, g = record
        law, a, b, c, self.pooled = draw(task, seed, codes)
        self.truth = law
        self.maximum = optimal(law, best)
        if task.startswith("lake"):
            require(self.maximum[self.start] < BOUND[task], "lake bound")
        self.preferred = [
            sum(1 << i for i, value in enumerate(row) if max(row) - value <= 1e-9)
            for row in table(law, self.maximum)
        ]
        self.first = table(a, optimal(b, best_b))
        other = table(c, optimal(c, best_c))
        self.mean = [
            [(x + y) / 2 for x, y in zip(q, r, strict=True)]
            for q, r in zip(self.first, other, strict=True)
        ]
        self.d, self.g = d, g
        require(len(g) == len(d) == len(a) and min(g + d) >= 0, "signal length")
        for x, y, m, v in zip(self.first, other, self.mean, g, strict=True):
            estimate = (max(x) + max(y)) / 2 - max(m)
            require(abs(estimate - v / 1e9) < 0.55e-9, "gap mismatch")
        self.a = a
        self.cache = {}

    def anchor(self, zero):
        require(
            all(max(m) - m[i] < 1e-9 for m, i in zip(self.mean, zero, strict=True)),
            "fallback mismatch",
        )
        self.zero = zero
        self.estimate = evaluate(self.a, zero, self.start)
        require(
            all(
                abs(x - y / 1e9) < 0.55e-9
                for x, y in zip(self.estimate, self.d, strict=True)
            ),
            "visit estimate",
        )
        self.values = evaluate(self.truth, zero)
        self.old = evaluate(self.truth, zero, self.start)
        self.start_value = self.values[self.start]

    def deploy(self, actions):
        if actions in self.cache:
            return self.cache[actions]
        s = self.start
        weights = evaluate(self.truth, actions, s)
        advantages = [
            utility(opts[a], self.values) - self.values[i]
            for i, (opts, a) in enumerate(zip(self.truth, actions, strict=True))
        ]
        total = sum(
            w * opts[a][0]
            for w, opts, a in zip(weights, self.truth, actions, strict=True)
        )
        effect = sum(w * x for w, x in zip(weights, advantages, strict=True))
        require(abs(total - self.start_value - effect) < 1e-9, "feedback identity")
        frozen = sum(w * x for w, x in zip(self.old, advantages, strict=True))
        output = total, weights, frozen, reachable(self.truth, actions, s)
        self.cache[actions] = output
        return output
