"""Strict decoder of the resident decision benchmark, independent of CUDA."""

from math import isfinite
from statistics import median

from workload import require


def ints(field):
    return tuple(map(int, field.split(",")))


def tree_bytes(width, budget, lanes):
    players = 2 if width == 4 else 1
    return (budget + 1) * lanes * (4 * (6 + width) + 8 * (1 + 3 * players + width))


def fixed_name(width, budget):
    if width == 32:
        return "T4"
    return "P16" if budget == 32 else "T16"


def decode(payload, cells, groups=16):
    rows = iter(payload.decode("ascii").splitlines())
    parsed = {}
    for key, params in cells.items():

        def row(kind, size, key=key):
            parts = next(rows, "").split()
            require(
                len(parts) == size + 2 and parts[:2] == [kind, key],
                f"{key}: expected {kind} with {size} columns",
            )
            return parts[2:]

        parsed[key] = Cell(params, row, groups)
    require(next(rows, None) is None, "trailing lines")
    return parsed


class Cell:
    def __init__(self, params, row, groups):
        w, b, n, _seed = self.params = params
        cpu = []
        for i in range(4):
            index, *times = map(int, row("cpu", 7))
            require(index == i and min(times) >= 0, "CPU times")
            if i:
                cpu.append(times)
        self.cpu = [median(col) for col in zip(*cpu, strict=True)]
        self.fixed, ns = row("fixed", 2)
        self.extra = self.fixed != "T16"
        require(
            self.fixed == fixed_name(w, b) and (int(ns) > 0) == self.extra,
            "fixed configuration",
        )
        self.cold = int(ns)
        model = row("model", 10)
        self.model = tuple(map(int, model[:-1]))
        self.levels = ints(model[-1])
        states, dp_bytes, depth = (
            (14113, 131716, {32: 5, 128: 7})
            if w == 4
            else (8193, 294916, {32: 4, 128: 5})
        )
        depth = depth[b]
        width, budget, table, setup, dp, edges, size, pack, pad = self.model
        require(
            (width, budget, table, edges, size)
            == (w, b, states * (16 * w + 12), (states - 1) * w, dp_bytes),
            "model size",
        )
        require(min(setup, dp, pack) > 0 and 0 <= pad <= b * n, "model cost")
        require(
            len(self.levels) == depth + 1
            and sum(self.levels) == n * (b + 1)
            and self.levels[0] == n
            and min(self.levels) >= 0,
            "depth histogram",
        )
        self.roots = [root(row("root", 12), lane, w, b, depth) for lane in range(n)]
        require(len({r[0] for r in self.roots}) == n, "duplicate roots")
        if not self.extra:
            require(all(r[3][2] == r[3][6] for r in self.roots), "T16 disagreement")
        self.layout = tuple(map(int, row("layout", 11)))
        slots = n * (b + 1) * 36
        require(
            self.layout[:7]
            == (
                tree_bytes(w, b, n),
                slots,
                slots + n * (12 + 8 * (w + 2)),
                n * (12 + 4 * w + 8 * (b // 4)),
                n * (12 + 4 * w + 8 * (b // 8)),
                3,
                depth,
            ),
            "workspace bytes",
        )
        require(min(self.layout[7:]) > 0, "setup clocks")
        self.errors = []
        for name in ("Serial", "Waves", "Block"):
            mode, err = row("check", 2)
            require(mode == name and 0 <= float(err) <= 1e-10, "device arithmetic")
            self.errors.append(float(err))
        self.actions = {}
        self.flips = {}
        for i, ref in enumerate((2, 3, 3, 3, 4, 5, 6)):
            method = i if i < 6 else 10
            if not self.extra and method == 10:
                self.actions[10] = self.actions[0]
                self.flips[10] = self.flips[0]
                continue
            code, flips, field = row("answer", 3)
            actual = self.actions[method] = ints(field)
            require(
                int(code) == method
                and len(actual) == n
                and min(actual) >= 0
                and max(actual) < w,
                "action rows",
            )
            losses = []
            for r, pick in zip(self.roots, actual, strict=True):
                a = r[3][ref]
                if a != pick:
                    losses.append(r[2][a] - r[2][pick])
                    if ref == 3:
                        require(r[5][a] - r[5][pick] <= 1e-11, "K flip outside tie")
            require(
                len(losses) == int(flips) and (ref not in (4, 5) or not losses),
                "changed actions",
            )
            self.flips[method] = (len(losses), max([0] + losses))
        self.pairs = paired(row, groups, 10 + int(self.extra))
        if not self.extra:
            self.pairs[10] = self.pairs[0]


def root(fields, lane, w, b, limit):
    pos, state, key, q, cpu, depth, mixed, counts, prob, expected, check, strong = (
        fields
    )
    state, key, depth = int(state), int(key), int(depth)
    require(
        int(pos) == lane
        and 0 <= state < (2352 if w == 4 else 1024)
        and 0 <= key < 2**32
        and 0 < depth <= limit,
        "root id",
    )
    q = ints(q)
    actions = ints(cpu) + (int(strong),)
    counts = ints(counts)
    policy = tuple(map(float, prob.split(",")))
    mixed, expected, check = map(float, (mixed, expected, check))
    require(
        len(q) == len(counts) == len(policy) == w
        and len(actions) == 7
        and min(actions) >= 0
        and max(actions) < w,
        "row width",
    )
    require(
        actions[1] == q.index(max(q)) and actions[3] == policy.index(max(policy)),
        "CPU decisions",
    )
    require(
        sum(counts) == b
        and min(counts) >= 0
        and abs(sum(policy) - 1) < 1e-12
        and all(
            0 <= p <= 1 and (p > 0) == (c > 0)
            for p, c in zip(policy, counts, strict=True)
        ),
        "quota support",
    )
    forecast = (b + 1) * mixed - b * expected
    require(
        mixed == check
        and isfinite(forecast)
        and abs(32 * forecast - round(32 * forecast)) <= 1e-9,
        "retained prediction",
    )
    return state, key, q, actions, counts, policy, depth


def paired(row, groups, size):
    results = {i: [] for i in range(size)}
    for group in range(groups + 1):
        runs = []
        for pass_no in range(2):
            times = {}
            for index in range(size):
                g, p, j, method, ns = map(int, row("clock", 5))
                require(
                    (g, p, j) == (group, pass_no, index)
                    and 0 <= method < size
                    and method not in times
                    and ns > 0,
                    "timing order",
                )
                times[method] = ns
            runs.append(times)
        require(list(runs[0]) == list(reversed(runs[1])), "opposing passes")
        if group:
            for method, pairs in results.items():
                pairs.append(runs[0][method] + runs[1][method])
    return results
