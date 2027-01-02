"""Check token use, path returns, and every stopping decision without Rust."""

from dataclasses import dataclass
from functools import cache

from diagram import BANDS, EPSILON, SCALE, board, check, plan, reward, weight
from panels import METHODS, REPEATS

TICKS = tuple((reward(t + 1), weight(t)) for t in range(16))


@cache
def edges(layout):
    tiles = board(layout)
    moves = {}
    for s, cell in enumerate(tiles):
        if cell in "GH":
            continue
        r, c = divmod(s, 8)
        options = []
        for step, valid in ((-1, c > 0), (8, r < 7), (1, c < 7), (-8, r > 0)):
            u = s + step if valid else s
            d = sum(divmod(u, 8))
            options.append((u, d > r + c and d in BANDS))
        moves[s] = options
    return moves


def optimal(layout, prices):
    # Forward propagation over all time-indexed walks, including loops and holes.
    moves = edges(layout)
    layer = {0: 0}
    final = []
    for bonus, w in TICKS:
        after = {}
        for s, base in layer.items():
            for a, (u, charged) in enumerate(moves[s]):
                v = base - w * prices[4 * s + a] if charged else base
                if u not in moves:
                    final.append(v + bonus * (u == 63))
                elif u not in after or v > after[u]:
                    after[u] = v
        layer = after
    return max(max(final), max(layer.values()))


def deploy(layout, prices, path):
    moves = edges(layout)
    digits = []
    while path > 1:
        path, a = divmod(path, 4)
        digits.append(a)
    check(path == 1 and len(digits) <= 16, "invalid action code")
    s = 0
    score = 0
    for t, a in enumerate(reversed(digits)):
        check(s in moves, "continued after termination")
        dest, charged = moves[s][a]
        if charged:
            score -= weight(t) * prices[4 * s + a]
        s = dest
    check(s == 63, "missed goal")
    return score + reward(len(digits))


@cache
def structure(layout):
    p = plan(layout)
    by_edge = {k: j for j, k in enumerate(p.order)}
    nodes = []
    watchers = [0] * len(p.order)
    parents = [0] * 19
    for i, (left, right) in enumerate(p.spans):
        group = []
        for k, w, j, r in p.arcs[left:right]:
            ix = by_edge[k]
            watchers[ix] |= 1 << i
            parents[j] |= 1 << i
            group.append((k, w, j, r, 1 << ix))
        nodes.append(group)
    return nodes, watchers, parents


def solve(layout, prices, seen, maximum):
    # Recompute every suffix from scratch and decode the first maximizer.
    p = plan(layout)
    nodes, _, _ = structure(layout)
    unknown = SCALE if maximum else 0
    values = [reward(14), reward(16)]
    next_arc = []
    for options in nodes[2:]:
        best = None
        for k, w, j, r, bit in options:
            v = values[j] - w * (prices[k] if seen & bit else unknown)
            if best is None or v > best:
                best = v
                choice = (k, j, r)
        values.append(best)
        next_arc.append(choice)
    required = []
    index = 0
    node = len(values) - 1
    while node > 1:
        k, node, offset = next_arc[node - 2]
        index += offset
        add = p.prefix[k] & ~seen
        if add:
            required.append(add)
    return values, p.codes[index], required


def estimate(layout, prices, seen, maximum):
    values, path, pending = solve(layout, prices, seen, maximum)
    return values[-1], path, pending


@dataclass(frozen=True)
class Measurement:
    case: object
    method: str
    value: int
    regret: int
    gap: int
    calls: int
    quotes: int
    rounds: int
    waves: int
    updates: int
    ns: int

    @property
    def clock(self):
        return self.ns / (1 if self.case.order == "0" else REPEATS)

    @property
    def service(self):
        return self.clock + 1000 * self.calls + 100 * self.rounds


def expected_method(case, method, pending, paid):
    full = (1 << len(plan(case.layout).order)) - 1
    if method == "static":
        return full
    if method in ("once", "limited"):
        return (
            (case.strict if method == "once" else case.loose)
            if not paid
            else full & ~paid
        )
    if method == "blocks":
        return (15 << paid.bit_count()) & full
    if method == "first":
        return pending[0]
    selected = 0
    for mask in pending:
        selected |= mask
    return selected


def updates(layout, changed, old, new):
    _, watchers, parents = structure(layout)
    dirty = 0
    while changed:
        bit = changed & -changed
        dirty |= watchers[bit.bit_length() - 1]
        changed ^= bit
    for i, (x, y) in enumerate(zip(old, new, strict=True)):
        if x != y:
            dirty |= parents[i]
    return dirty.bit_count()


def shortest_batch(reached, edges):
    # A later edge can reach a node sooner than its first scheduled predecessor.
    distance = {s: 0 for s in reached}
    changed = True
    while changed:
        changed = False
        for u, v in edges:
            if u in distance and distance.get(v, 99) > 1 + distance[u]:
                distance[v] = 1 + distance[u]
                changed = True
    check(all(u in distance for u, _ in edges), "missing state token")
    reached.update(distance)
    return 1 + max(distance[u] for u, _ in edges)


class Audit:
    def __init__(self, case):
        self.case = case
        self.p = plan(case.layout)
        self.prices = case.prices()
        self.optimum = optimal(case.layout, self.prices)
        self.solutions = {}
        self.routes = {}

    def solve(self, paid, maximum=False):
        key = paid, maximum
        if key not in self.solutions:
            self.solutions[key] = solve(self.case.layout, self.prices, paid, maximum)
        return self.solutions[key]

    def verify(self, line, arm):
        check(
            len(line) >= 10 and line[:2] == ["D", arm],
            "missing decision or method order",
        )
        path, lower, upper, fees, waves, work, ns = map(int, line[2:9])
        check(ns > 0, "invalid clock")
        method = METHODS[int(arm)]
        trace = tuple(int(x, 16) for x in line[9:])
        if method in ("whole", "rebuild"):
            check(
                self.routes.setdefault("whole", trace) == trace,
                "changed full repair trajectory",
            )
        limited = method in ("bounded", "limited")
        paid = queries = depth = operations = 0
        reached = {0}
        old, choice, pending = self.solve(0)
        if limited:
            bottom, alternative, _ = self.solve(0, True)
        for batch in trace:
            check(
                pending and (not limited or old[-1] - bottom[-1] > EPSILON),
                "late stopping",
            )
            expected = expected_method(self.case, method, pending, paid)
            check(
                batch == expected and batch > 0 and not paid & batch,
                "incorrect new probes",
            )
            batch_edges = []
            for i, k in enumerate(self.p.order):
                if batch >> i & 1:
                    batch_edges.append((k // 4, self.p.moves[k]))
                    queries += int(k in self.p.gates)
            depth += shortest_batch(reached, batch_edges)
            paid |= batch
            new, choice, pending = self.solve(paid)
            operations += (
                17
                if method in ("static", "rebuild")
                else updates(self.case.layout, batch, old, new)
            )
            old = new
            if limited:
                revised, alternative, _ = self.solve(paid, True)
                operations += updates(self.case.layout, batch, bottom, revised)
                bottom = revised
        check(
            (queries, depth, operations) == (fees, waves, work),
            "mismatched operation counts",
        )
        check(upper == old[-1], "invalid optimistic value")
        if (
            limited
            and paid.bit_count() < len(self.p.order)
            and upper - bottom[-1] <= EPSILON
        ):
            check((path, lower) == (alternative, bottom[-1]), "wrong bounded path")
        else:
            check(
                not pending and lower == upper and path == choice, "invalid exact stop"
            )
        v = deploy(self.case.layout, self.prices, path)
        check(
            lower <= v <= self.optimum <= upper
            and upper - lower <= (EPSILON if limited else 0),
            "regret bound",
        )
        return Measurement(
            self.case,
            method,
            v,
            self.optimum - v,
            upper - lower,
            paid.bit_count(),
            fees,
            len(trace),
            waves,
            work,
            ns,
        )
