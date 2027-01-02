"""Recover the labels, treatment assignments, and charged rows independently."""

import gzip
import math
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache

import design
from audit import decision, pairs, strip_clock
from oracle import WORD, Root, Stream, mask, plausible, roots, standardized
from plan import BUDGETS, DRAWS, POOL, require


@cache
def winners():
    return design.anchors()


def round_positive(value):
    whole = math.floor(value)
    return whole + int(value - whole >= 0.5)


def signals(root):
    mean = tuple((x + y) / 2 for x, y in zip(root.q, root.r, strict=True))
    weights = [math.exp(z) for z in standardized(mean)]
    total = math.fsum(weights)
    entropy = -math.fsum(w / total * math.log(w / total) for w in weights)
    return {
        "overlap": len(plausible(root.q, root.r)),
        "entropy": round_positive(1e6 * entropy),
    }


@cache
def profile(k, budget):
    """Predict the final multiset of visits without knowing any Q scores."""
    allotment = budget // (k - 1).bit_length()
    counts = [0] * k
    remaining = budget
    while remaining:
        visits = remaining if k == 2 else min(remaining, k * max(1, allotment // k))
        whole, extra = divmod(visits, k)
        for i in range(k):
            counts[i] += whole + (i < extra)
        remaining -= visits
        k = max(2, k // 2)
    return counts


def verify_decision(text, method, budget, root):
    result = decision(text, method, budget, root, True)
    visits = list(map(int, text.rsplit(",", root.n)[1:]))
    expected = profile(result.mask.bit_count(), budget)
    require(sorted(filter(None, visits), reverse=True) == expected, "halving quotas")
    require(visits[result.action] == expected[0], "not a visit leader")
    return result


@dataclass
class Cost:
    pools: int = 0
    observations: int = 0
    decisions: int = 0
    visits: int = 0
    recurrent: int = 0
    fit_ns: int = 0
    search_ns: int = 0

    def values(self):
        return [
            self.pools,
            self.observations,
            2 * POOL * self.pools,
            self.decisions,
            self.visits,
            self.decisions,
            self.recurrent,
            self.fit_ns,
            self.search_ns,
        ]


@dataclass
class Sample:
    task: str
    number: int
    budget: int
    depth: int
    inputs: list
    features: list
    searches: dict

    def select(self, caps):
        require(len(caps) == POOL, "missing width")
        return [self.searches[k][i] for i, k in enumerate(caps)]


def read_pool(rows, task, index, seed, cost):
    header, elapsed = next(rows)
    require(
        header == ["P", task, str(index), str(seed), str(DRAWS[task])],
        "wrong pool or fitting cost",
    )
    cost.pools += 1
    cost.observations += DRAWS[task]
    cost.fit_ns += elapsed[0]
    inputs, features = [], []
    caps = design.widths(task)
    for identity in roots(task, seed):
        row, _ = next(rows)
        root = Root.read(row[:6], identity)
        calculated = signals(root)
        require(
            row[6:] == [str(calculated["overlap"]), str(calculated["entropy"])],
            "forecast signals",
        )
        for k in caps:
            root.masks[True, k] = mask(root.mean, k)
        inputs.append(root)
        features.append(calculated)
    require(len(inputs) == POOL, "incomplete root list")
    shuffle = Stream(WORD ^ seed)
    for budget in BUDGETS:
        rule, _, depth = winners()[task, budget]
        depths = (depth, 0) if depth else (0,)
        order = [(k, h) for k in caps for h in depths]
        shuffle.shuffle(order)
        grids = {h: {} for h in depths}
        for k, h in order:
            row, ns = next(rows)
            method = f"mean-{rule}-{k}-{h}"
            require(row[:3] == ["D", str(budget), method], "changed policy or order")
            values = [
                verify_decision(text, method, budget, root)
                for text, root in zip(row[3:], inputs, strict=True)
            ]
            grids[h][k] = values
            cost.decisions += len(values)
            cost.visits += sum(d.visits for d in values)
            cost.recurrent += sum(d.recurrent for d in values)
            cost.search_ns += ns[0]
        for h, grid in grids.items():
            require(set(grid) == set(caps), "incomplete grid")
            yield Sample(task, index, budget, h, inputs, features, grid)


def read_panel(path, salts, panel, costs, repeat=None):
    with ExitStack() as files:
        filename = f"{panel}.tsv.gz"
        data = files.enter_context(gzip.open(path / filename, "rt", encoding="ascii"))
        if repeat:
            require(
                not (path / filename).samefile(repeat / filename), "same repeat archive"
            )
            other = files.enter_context(
                gzip.open(repeat / filename, "rt", encoding="ascii")
            )
            rows = pairs(data, other)
        else:
            rows = ((fields, (clock,)) for fields, clock in map(strip_clock, data))
        for task, i, seed in design.jobs(salts, panel):
            yield from read_pool(rows, task, i, seed, costs[panel, task])
        require(next(rows, None) is None, "extra data")
