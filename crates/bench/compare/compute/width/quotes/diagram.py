"""Construct and certify fixed plans directly from the public lake layout."""

import sys
from collections import Counter, defaultdict, deque
from functools import cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))
import oracle

BOARDS, Stream = oracle.BOARDS, oracle.Stream

sys.path.pop(0)
LAYOUTS = ("lake", "hole")
LAWS = ("shared", "mixed", "independent")
UNIT = 10**36
SCALE = 10_000
EPSILON = UNIT // 50
BANDS = (3, 5, 8, 10)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def reward(length):
    power = length - 1
    return 97**power * UNIT // 100**power


def weight(step):
    return 12 * 97**step * UNIT // (100 ** (step + 1) * SCALE)


def board(layout):
    check(layout in LAYOUTS, "unknown layout")
    original = BOARDS["lake8"]
    return original if layout == "lake" else original[:18] + "H" + original[19:]


def distance(s):
    return sum(divmod(s, 8))


def transitions(layout):
    moves = {}
    gates = {}
    for s, tile in enumerate(board(layout)):
        if tile in "HG":
            continue
        r, c = divmod(s, 8)
        for a, (dr, dc) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
            x, y = r + dr, c + dc
            u = 8 * x + y if 0 <= x < 8 and 0 <= y < 8 else s
            edge = 4 * s + a
            moves[edge] = u
            if distance(s) < distance(u) and distance(u) in BANDS:
                gates[edge] = 2 * BANDS.index(distance(u)) + int(x >= y)
    return moves, gates


def simple(moves, s=0, visited=1, path=()):
    if s == 63:
        yield path
    elif len(path) + 14 - distance(s) <= 16:
        for k in range(4 * s, 4 * s + 4):
            if k in moves and not visited >> moves[k] & 1:
                u = moves[k]
                yield from simple(moves, u, visited | (1 << u), (*path, k))


def code(path):
    number = 1
    for k in path:
        number = 4 * number + k % 4
    return number


def dominates(left, right):
    # The maximum extra charge is the sum of all positive coefficient differences.
    u, a = left
    v, b = right
    return u - v >= SCALE * sum(max(0, c - b.get(k, 0)) for k, c in a.items())


def reduce_paths(moves, gates):
    ids = {}
    count = 0
    for path in simple(moves):
        key = (len(path), tuple((k, t) for t, k in enumerate(path) if k in gates))
        ids.setdefault(key, code(path))
        count += 1
    costs = {(n, p): (reward(n), {k: weight(t) for k, t in p}) for n, p in ids}
    check(min(n for n, _ in ids) == 14, "missing shortest path")
    check(
        max(u - SCALE * sum(a.values()) for u, a in costs.values()) > EPSILON,
        "cycle erasure",
    )
    keep = {
        k: v
        for k, v in costs.items()
        if not any(j != k and dominates(w, v) for j, w in costs.items())
    }
    check(
        all(any(dominates(w, v) for w in keep.values()) for v in costs.values()),
        "unsupported removal",
    )
    return ids, keep, (count, len(ids), len(keep))


def witnesses(keep):
    # Against each cheap path set every other fee to a common positive level.
    # Each strict pair forces a distinct query even for the bounded comparator.
    profiles = list(keep.values())
    required = {k for _, row in profiles for k in row}
    found = {}
    for price in (4000, 5000, 6000, 3000, 7000, 8000, 2000, 9000, 10000, 1000):
        if len(found) == len(required):
            break
        for _, cheap in profiles:
            missing = set(cheap) - found.keys()
            if not missing:
                continue
            scores = [
                (u - price * sum(c for j, c in a.items() if j not in cheap), a)
                for u, a in profiles
            ]
            for k in missing:
                avoid = max(v for v, a in scores if k not in a)
                free = max(v for v, a in scores if k in a)
                dear = max(v - SCALE * a[k] for v, a in scores if k in a)
                gap = min(free - avoid, avoid - dear)
                if gap > EPSILON:
                    found[k] = (price, tuple(sorted(cheap)), gap)
    check(set(found) == required, "missing necessary edge witness")
    return found


def backbone(moves, required):
    sources = {k // 4 for k in required}
    check({distance(s) for s in sources} == {2, 4, 7, 9}, "unexpected source distance")
    check(sources.isdisjoint(moves[k] for k in required), "overlapping targets")
    # Any feasible fixed order also needs at least one arrival at distances 1 and 6.
    extra = [
        [s for s in range(64) if distance(s) == d and 4 * s in moves] for d in (1, 6)
    ]
    for pair in product(*extra):
        desired = sources.union(pair)
        order = []
        active = {0: 0}
        prefix = {}
        pending = deque([0])
        while pending:
            s = pending.popleft()
            for k in range(4 * s, 4 * s + 4):
                u = moves[k]
                if k not in required and (u not in desired or u in active):
                    continue
                prefix[k] = active[s] | (1 << len(order))
                order.append(k)
                if u not in active:
                    active[u] = prefix[k]
                    pending.append(u)
        if required.issubset(order):
            check(len(order) == len(required) + len(sources) + 2, "static lower bound")
            return order, prefix, pair
    raise ValueError("failed to attain lower bound")


def compress(keep, ids):
    # Hash-cons suffixes in action order. Offsets decode complete walks even at ties.
    groups = {}

    def merge(rows):
        if not all(row for _, row in rows):
            check(len(rows) == 1 and rows[0][0] in (14, 16), "inconsistent terminal")
            return int(rows[0][0] == 16)
        children = defaultdict(list)
        for n, row in rows:
            children[row[0]].append((n, row[1:]))
        key = tuple((k, t, merge(sub)) for (k, t), sub in sorted(children.items()))
        return groups.setdefault(key, len(groups) + 2)

    root = merge(list(keep))
    check(root == 18, "unexpected suffix count")
    spans = [(0, 0), (0, 0)]
    labels = [[(14, ())], [(16, ())]]
    arcs = []
    for group, index in groups.items():
        check(index == len(spans), "incorrect suffix order")
        start = len(arcs)
        current = []
        for k, t, node in group:
            arcs.append((k, weight(t), node, len(current)))
            current.extend((n, ((k, t), *row)) for n, row in labels[node])
        spans.append((start, len(arcs)))
        labels.append(current)
    check(sorted(keep) == sorted(labels[root]), "incomplete suffix graph")
    return spans, arcs, [ids[k] for k in labels[root]]


class Plan:
    def __init__(self, layout):
        self.moves, self.gates = transitions(layout)
        ids, self.keep, self.counts = reduce_paths(self.moves, self.gates)
        self.witness = witnesses(self.keep)
        needed = set(self.witness)
        self.order, self.prefix, self.aux = backbone(self.moves, needed)
        self.spans, self.arcs, self.codes = compress(self.keep, ids)
        counts = Counter(k for _, charges in self.keep.values() for k in charges)
        hot = []
        for k in sorted(needed, key=lambda k: (-counts[k], k)):
            hot.extend(
                j
                for j in range(len(self.order))
                if self.prefix[k] >> j & 1 and j not in hot
            )
        check(sorted(hot) == list(range(len(self.order))), "incomplete priority order")
        self.orders = {"canonical": list(range(len(hot))), "frequency": hot}

    def masks(self):
        for name, order in self.orders.items():
            mask = 0
            for length, j in enumerate(order[:-1], 1):
                mask |= 1 << j
                yield name, length, mask

    def render(self, layout):
        parents = [0] * 19
        watch = [0] * 256
        for i, (start, end) in enumerate(self.spans):
            for k, _, child, _ in self.arcs[start:end]:
                parents[child] |= 1 << i
                watch[k] |= 1 << i
        available = [0] * 64
        for j, k in enumerate(self.order):
            available[k // 4] |= 1 << j
        fields = {
            "available": available,
            "order": [(k, self.moves[k]) for k in self.order],
            "gates": list(self.gates.items()),
            "spans": self.spans,
            "arcs": self.arcs,
            "codes": self.codes,
            "prefix": [self.prefix.get(k, 0) for k in range(256)],
            "watch": watch,
            "up": parents,
        }
        return (
            f"static {layout.upper()}: Plan = Plan {{"
            + "".join(f"{key}:&{value}," for key, value in fields.items())
            + "};\n"
        )


@cache
def plan(layout):
    return Plan(layout)
