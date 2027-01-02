"""Reconstruct the CPU and CUDA workloads without loading the training runtime."""

from math import fsum, isfinite
from statistics import median

from inputs import EXPECTED, METHODS, PROFILED, TIMED, ints, paired, require, tree_bytes


def values(csv):
    out = tuple(map(float, csv.split(",")))
    require(len(out) == 32 and all(map(isfinite, out)), "incomplete score vector")
    return out


def root(fields, lane, budget):
    pos, s, key, q, actions, counts, policy, estimate, prediction, one = fields
    s, key = int(s), int(key)
    require(int(pos) == lane and 0 <= s < 1024 and 0 <= key < 2**32, "invalid root")
    q, actions, counts = map(ints, (q, actions, counts))
    policy, one = map(values, (policy, one))
    require(
        len(actions) == 8 and min(actions) >= 0 and max(actions) < 32,
        "invalid decision",
    )
    require(
        len(q) == len(counts) == 32 and min(counts) >= 0 and sum(counts) == budget,
        "visit budget",
    )
    require(
        all((p > 0) == (k > 0) and p >= 0 for p, k in zip(policy, counts, strict=True))
        and abs(fsum(policy) - 1) < 1e-11,
        "policy support or mass",
    )
    require(
        (actions[0], actions[1]) == (policy.index(max(policy)), one.index(max(one))),
        "incorrect host argmax",
    )
    require(all(isfinite(float(x)) for x in (estimate, prediction)), "nonfinite root")
    return s, key, q, actions, counts, policy, one


def launches(i, b, depth):
    return (b + 3, depth + 3, 3, 3, 3, 2, 1, 1, 2, 2, 3, 3, 2, 2, 1, 1)[i]


def metadata(fields, params):
    _, b, n, seed = params
    k, budget, size, depth, table, dp, memory, edges, features, initial = map(
        int, fields
    )
    require(
        (k, budget, size, depth, memory, edges)
        == (seed, b, n, {32: 4, 128: 5}[b], 294916, 262144),
        "incorrect setup",
    )
    require(min(table, dp, features, initial) > 0, "host setup cost")
    return depth, (table, dp, memory, edges, features, initial)


class Cell:
    def __init__(self, params, row, groups):
        self.params = params
        w, b, n, _ = params
        d, self.setup = metadata(row("setup", 10), params)
        self.depth = d
        count, distinct, levels, pack, children = row("layout", 5)
        self.count, self.distinct, self.pack, self.children = map(
            int, (count, distinct, pack, children)
        )
        self.levels = ints(levels)
        require(
            self.count == n * (b + 1) == sum(self.levels)
            and self.levels[0] == n
            and len(self.levels) == d + 1
            and min(self.levels) >= 0
            and self.pack > 0
            and n <= self.distinct <= min(self.count, 8192),
            "model requests",
        )
        cpu = []
        for repeat in range(4):
            r, *times = map(int, row("cpu", 11))
            require(r == repeat and min(times) >= 0, "host clocks")
            if repeat:
                cpu.append(times)
        self.cpu = [median(x) for x in zip(*cpu, strict=True)]
        self.roots = [root(row("row", 10), i, b) for i in range(n)]
        require(len({r[0] for r in self.roots}) == n, "duplicate starts")
        require(
            self.children == 32 * len({r[0] % 32 for r in self.roots}),
            "successor count",
        )
        self.load, self.transfer = map(int, row("startup", 2))
        require(min(self.load, self.transfer) > 0, "startup clocks")
        self.workspace = tuple(map(int, row("workspace", 9)))
        size = tree_bytes(w, b, n)
        require(
            self.workspace[:7]
            == (
                7620512 + 48 * self.count + 284 * n,
                6506264 + 264 * n,
                size,
                size,
                n * (140 + 2 * b),
                n * (140 + b),
                3,
            )
            and min(self.workspace[7:]) > 0,
            "device allocations",
        )
        self.errors = {}
        for i in PROFILED:
            j, c, *errors = row("error", 5)
            e = self.errors[i] = tuple(map(float, errors))
            require(
                int(j) == i
                and int(c) == launches(i, b, d)
                and 0 <= e[0] <= 1e-6
                and 0 <= e[1] <= 1e-5
                and 0 <= e[2] <= 1e-4,
                "device cross-check",
            )
            if i >= 6:
                require(e[1:] == (0, 0), "unexpected search error")
        self.actions = {}
        self.flips = {}
        for i, ref in enumerate(EXPECTED):
            code, changes, picks = row("answer", 3)
            actual = self.actions[i] = ints(picks)
            require(
                int(code) == i
                and len(actual) == n
                and min(actual) >= 0
                and max(actual) < w,
                "action list",
            )
            losses = []
            for r, a in zip(self.roots, actual, strict=True):
                fixed = r[3][ref]
                if a != fixed:
                    losses.append(r[2][fixed] - r[2][a])
                    if ref <= 1:
                        scores = r[5 + ref]
                        err = self.errors[i][2 if ref == 0 else 0]
                        require(
                            scores[fixed] - scores[a] <= 2 * err + 1e-14,
                            "flip outside score tolerance",
                        )
            require(
                int(changes) == len(losses) and (ref not in (4, 5) or not losses),
                "incorrect flip count",
            )
            self.flips[i] = len(losses), max([0, *losses])
        require(len(self.actions) == len(METHODS), "method count")
        self.pairs = paired(row, groups, len(TIMED))

    def rows(self, i):
        # Cached table controls do no network work inside a timed decision.
        n = self.params[2]
        return (
            self.count,
            self.count,
            self.count,
            self.distinct,
            8192,
            0,
            32 * n,
            0,
            0,
            0,
            0,
            0,
            self.children,
            8192,
            8192,
            8192,
        )[i]


def decode(payload, cases, groups=16):
    lines = iter(payload.decode("ascii").splitlines())
    parsed = {}
    for key, params in cases.items():

        def row(kind, count, name=key):
            fields = next(lines, "").split()
            require(
                fields[:2] == [kind, name] and len(fields) == count + 2,
                f"{name}: expected {kind}",
            )
            return fields[2:]

        parsed[key] = Cell(params, row, groups)
    require(next(lines, None) is None, "extra record")
    return parsed
