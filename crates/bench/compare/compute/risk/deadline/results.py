"""Select schedules by paired development and validation tasks, then aggregate held-out trajectories."""

import math
from collections import defaultdict

from audit import D
from build import CAPS, NAMES, H, require, table
from statistics_check import ZERO, Cell, changes, descriptive, gates

FIELDS = (
    "reward",
    "goal",
    "any",
    "repeat",
    "two",
    "shortfall",
    "ticks",
    "partial",
    "cut",
    "idle",
    "reset",
    "issues",
)


class Means:
    def __init__(self):
        self.values = defaultdict(list)
        self.count = defaultdict(int)

    def add(self, key, data):
        row = self.values[key]
        if not row:
            row.extend([0.0] * len(data))
        require(len(data) == len(row), "matrix width")
        for j, x in enumerate(data):
            row[j] += x
        self.count[key] += 1

    def get(self, key):
        n = self.count[key]
        require(n > 0, "missing row")
        return [x / n for x in self.values[key]]

    def report(self, names):
        return table(
            [
                names,
                *[
                    [*key, self.count[key], *self.get(key)]
                    for key in sorted(self.values)
                ],
            ]
        )


class Tuning:
    def __init__(self):
        self.means = Means()
        self.failures = defaultdict(int)

    def add(self, phase, i, _, literal, fits):
        family = i // 3 % 2
        for (h, mask), score in literal.items():
            self.means.add((family, h, 0, "Literal", mask), score[:2])
        for (h, cap, k), row in fits.items():
            self.failures[cap] += row.failed
            for name, score in zip(NAMES, row.scores, strict=True):
                self.means.add((family, h, cap, name, k), score[:2])


def reachable(family, h, mask):
    """Only reachable choices can distinguish fixed menus on this generator."""
    stack = [(h, 0)]
    actions = set()
    while stack:
        left, s = stack.pop()
        if s == 5:
            continue
        later = sum(D[2 * s + 3 :: 2])
        if left < D[2 * s + 1] + later:
            continue
        fast = (mask >> s) & 1 or left < D[2 * s] + later
        j = 2 * s + int(fast)
        if (left, s, j) in actions:
            continue
        actions.add((left, s, j))
        for ticks in (D[j], D[j] + 4):
            if left >= ticks:
                stack.append((left - ticks, s + 1))
                stack.append((left - ticks, max(0, s - 1) if family else 0))
    return frozenset(actions)


def finalists(key, ranking):
    family, h, _, name = key
    if name != "Literal":
        return ranking[:2]
    first = ranking[0]
    signature = reachable(family, h, first)
    for rival in ranking[1:]:
        if reachable(family, h, rival) != signature:
            return [first, rival]
    raise ValueError("no distinct menu")


def choose(dev, valid):
    picks = {}
    trace = [
        [
            "family",
            "deadline",
            "budget",
            "policy",
            "choice",
            "dev_return",
            "dev_goal",
            "rank",
            "finalist",
            "val_return",
            "val_goal",
            "selected",
        ]
    ]
    for family in range(2):
        for h in H:
            for cap, name in [(0, "Literal"), *((n, m) for n in CAPS for m in NAMES)]:
                size = 32 if name == "Literal" else 7 if cap else 1
                key = (family, h, cap, name)

                def ordered(prefix, n, first, second):
                    def val(means, i):
                        item = (*prefix, i)
                        require(means.count[item] == 384, "selection count")
                        return means.get(item)

                    a = [val(first, i) for i in range(n)]
                    b = [val(second, i) for i in range(n)]

                    def order(x, i):
                        r, g = x[i]
                        return (-g, -r, i) if prefix[3] == "Finish" else (-r, i)

                    ranking = sorted(range(n), key=lambda i: order(a, i))
                    short = finalists(prefix, ranking)
                    top = min(short, key=lambda i: order(b, i))
                    return a, b, ranking, short, top

                devscores, vals, ranking, short, winner = ordered(
                    key, size, dev.means, valid.means
                )
                picks[key] = winner
                for k in range(size):
                    trace.append(
                        [
                            *key,
                            k,
                            *devscores[k],
                            ranking.index(k) + 1,
                            int(k in short),
                            *vals[k],
                            int(k == winner),
                        ]
                    )
    return picks, table(trace)


def compact(picks):
    if not picks:
        return ""
    out = []
    for family in range(2):
        for h in H:
            out.append(picks[family, h, 0, "Literal"])
            out.extend(
                picks[family, h, cap, name] for cap in (200, 300) for name in NAMES
            )
    return " ".join(map(str, out))


class Work:
    """Keep preparation, the ordinary benchmark, and transfer distinct."""

    def __init__(self, preparation):
        self.preparation = preparation
        self.failed = defaultdict(int)
        self.solves = Means()

    def record(self, cap, shifted, label, fit):
        self.failed[cap, shifted, label] += fit.failed
        self.solves.add((cap, shifted, label), [fit.solves + 1])

    def mean(self, cap, label):
        return self.solves.get((cap, 0, label))[0]

    def blocked(self, cap, contrast):
        label = "shared" if contrast == "paired" else "tuned"
        return bool(
            self.failed[cap, 0, label]
            or (contrast == "zero" and self.failed[0, 0, "tuned"])
        )


class Analysis:
    def __init__(self, picks, failures):
        self.picks = picks
        self.ledger = Work(failures)
        self.cells = defaultdict(Cell)
        self.blocks = defaultdict(lambda: [[0.0] * 8 for _ in range(2048)])
        self.contrasts = defaultdict(lambda: [[0.0] * 8 for _ in range(2048)])
        self.means = Means()
        self.work = Means()
        self.scope = Means()
        self.promises = Means()

    def add(self, phase, i, bills, literal, fits):
        panel = 1 if phase == "blind1" else 2
        f, band = i // 4 % 2, i % 4
        block = (panel - 1) * 1024 + i // 8
        shifted = int(band == 3)
        for (_, cap, _), row in fits.items():
            self.ledger.failed[cap, shifted, "all"] += row.failed
        for h in H:
            zero = fits[h, 0, 0].scores
            menu = literal[h, self.picks[f, h, 0, "Literal"]]
            for cap in CAPS:
                codes = [self.picks[f, h, cap, name] for name in NAMES]
                plan = [fits[h, cap, k] for k in codes]
                own = [p.scores[j] for j, p in enumerate(plan)]
                fixed, _, tuned, feedback, _ = own
                anchor = plan[0]
                paired = anchor.scores[2]

                for label, p, q, y in (
                    ("paired", anchor, paired, fixed),
                    ("tuned", plan[2], tuned, fixed),
                    ("feedback", plan[2], tuned, feedback),
                    ("literal", plan[2], tuned, menu),
                    ("zero", plan[2], tuned, zero[2]),
                    ("zeroRoute", plan[2], tuned, zero[0]),
                    ("zeroRefresh", plan[2], tuned, zero[3]),
                    ("zeroFree", plan[2], tuned, zero[1]),
                ):
                    if label in ZERO and cap == 0:
                        continue
                    change = changes(q, y)
                    self.cells[cap, label, f, band, h].add(change, p, y, (panel, i))
                    if not shifted:
                        sums = self.blocks[cap, label][block]
                        for j, a in enumerate(change):
                            sums[j] += a
                for name, x, y in (
                    ("Free-Route", anchor.scores[1], fixed),
                    ("Match-Free", paired, anchor.scores[1]),
                    ("Match-Refresh", paired, anchor.scores[3]),
                    ("Match-Finish", paired, anchor.scores[4]),
                    ("Tuned-Free", tuned, own[1]),
                    ("Tuned-Finish", tuned, own[4]),
                ):
                    sums = self.contrasts[cap, shifted, name][block]
                    for j, a in enumerate(changes(x, y)):
                        sums[j] += a
                data = {**dict(zip(NAMES, own, strict=True)), "Literal": menu}
                data.update(
                    {f"{NAMES[j]}Shared": anchor.scores[j] for j in range(1, 5)}
                )
                for label, score in data.items():
                    self.means.add((cap, shifted, h, label), score)
                    self.scope.add((cap, shifted, f, label), score)
                for label, r, k in (
                    ("shared", anchor, codes[0]),
                    ("tuned", plan[2], codes[2]),
                ):
                    self.ledger.record(cap, shifted, label, r)
                    trial = r.scores[2]
                    declared = r.targets[0]
                    self.promises.add(
                        (cap, shifted, label, h),
                        [
                            declared,
                            r.targets[2],
                            trial[1],
                            trial[1] + 1e-8 < declared,
                            max(0, declared - trial[1]),
                            trial[1] + 1e-8 < r.scores[0][1],
                            trial[1] + 0.01 < r.scores[0][1],
                            trial[1] - r.scores[4][1],
                            r.solves,
                            0 < r.weight < 1,
                        ],
                    )
                    bill = bills[cap, k]
                    self.work.add(
                        (cap, shifted, label), [*bill[1:8], r.solves, 0 < r.weight < 1]
                    )

    def payback(self):
        lines = [
            [
                "budget",
                "reference",
                "price",
                "gain",
                "single_use_max_price",
                "minimum_reuse",
                "gain_at_20",
                "premium_over_zero_goal",
                "premium_over_zero_fall",
            ]
        ]
        for cap, reference in ((c, r) for c in CAPS[1:] for r in (*ZERO, "literal")):
            changes = self.blocks[cap, reference]
            means = [math.fsum(row) / 2048 / 30 for row in zip(*changes, strict=True)]
            gain = means[0]
            for c in (0.001, 0.01):
                pay = math.floor(cap * c / gain) + 1 if gain > 0 else "none"
                lines.append(
                    [
                        cap,
                        reference,
                        c,
                        gain,
                        gain / cap if gain > 0 else "none",
                        pay,
                        gain - cap * c / 20,
                        *means[1:3],
                    ]
                )
        return table(lines)

    def summarize(self):
        require(len(self.cells) == 20 * 2 * 4 * 5, "gate count")
        work = [
            "budget",
            "shift",
            "allocation",
            "tasks",
            "calls",
            "calibration",
            "express",
            "commands",
            "discarded",
            "censored",
            "complete_drops",
            "rounds",
            "draws",
        ]
        vows = [
            "budget",
            "shift",
            "allocation",
            "deadline",
            "tasks",
            "floor",
            "predicted",
            "goal",
            "below_floor",
            "deficit",
            "below_route",
            "lost_1pp",
            "vs_finish",
            "rounds",
            "draws",
        ]
        return {
            **gates(self.blocks, self.cells, self.ledger),
            "matrix.tsv": self.means.report(
                ["budget", "shift", "deadline", "method", "tasks", *FIELDS]
            ),
            "families.tsv": self.scope.report(
                ["budget", "shift", "family", "method", "tasks", *FIELDS]
            ),
            "costs.tsv": self.work.report(work),
            "completion.tsv": self.promises.report(vows),
            "payback.tsv": self.payback(),
            "contrasts.tsv": descriptive(self.contrasts),
        }
