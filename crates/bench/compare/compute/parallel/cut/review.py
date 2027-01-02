"""Check the cost and opportunity of changing the first reply at cut two."""

# usage: review.py --records DIR [--fresh]

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path

from prefix import CUT, HERE, best, mask, read, require

GRID = tuple(product(range(5), repeat=2))
T, P = (2, 2), (2, 0)
READS = {"T": T, "P": P, "K": (4, 0), "U": (0, 0), "Q": (4, 4), "Z4": None}


def mean(values):
    xs = list(values)
    return Fraction(sum(xs), len(xs))


def normalized(gap, span):
    return Fraction(gap, span) if span else Fraction(0)


def shortlist(slots, slopes):
    scores = {
        s.index: s.base if slopes is None else s.base + s.scale * s.estimate(slopes)
        for s in slots
    }
    return mask(best(scores, 4))


@dataclass
class Decision:
    index: int
    prior: int
    rich: int
    slots: list
    span: int
    picked: dict
    loss: dict
    first: int
    native: int
    direct: int

    def regret(self, method):
        return normalized(self.loss[method], self.span)


def decision(index, prior, rich, slots, live, truth, native, direct):
    picked = {m: shortlist(slots, m) for m in (*GRID, None)}
    require(picked[T] == live, "native shortlist mismatch")
    optimum = max(truth.values())
    loss = {
        m: optimum - max(s.label for s in slots if kept & (1 << s.index))
        for m, kept in picked.items()
    }
    first = optimum - max(s.label for s in slots)
    return Decision(
        index,
        prior,
        rich,
        slots,
        optimum - min(truth.values()),
        picked,
        loss,
        first,
        optimum - truth[native],
        optimum - truth[direct],
    )


def select(data, parity):
    """All four settings of the held-out input stay in the same fold."""
    train = [r for r in data if r.index % 2 != parity]
    require(len(train) == 64 and len({r.index for r in train}) == 16, "incomplete fold")
    keys = {
        m: (sum(r.regret(m) for r in train), abs(m[0] - 2) + abs(m[1] - 2), m)
        for m in GRID
    }
    one = min((m for m in GRID if m[0] == m[1]), key=keys.get)
    return {**READS, "one": one, "two": min(GRID, key=keys.get)}


def fmt(x):
    return f"{float(x):.9f}" if isinstance(x, Fraction) else str(x)


def table(header, rows):
    names = header.split()
    out = ["\t".join(names)]
    for row in rows:
        require(len(row) == len(names), "table columns")
        out.append("\t".join(map(fmt, row)))
    return "\n".join(out) + "\n"


def compare(task, data, models):
    results = {}
    rows = []
    for name in models[0]:
        costs = []
        squared = []
        gains = defaultdict(list)
        severe = [[], []]
        changed = saved = harmed = 0
        for r in data:
            m = models[r.index % 2][name]
            a, b = r.loss[T], r.loss[m]
            changed += r.picked[m] != r.picked[T]
            saved += a > 0 and b == 0
            harmed += a == 0 and b > 0
            delta = normalized(a - b, r.span)
            if delta >= Fraction(1, 4):
                severe[0].append(r.index)
            if delta <= Fraction(-1, 4):
                severe[1].append(r.index)
            costs.append(b)
            gains[r.index].append(delta)
            if m is not None:
                squared.extend((s.estimate(m) - s.label) ** 2 for s in r.slots)
        require(
            len(gains) == 32 and all(len(ds) == 4 for ds in gains.values()),
            "incomplete pairs",
        )
        paired = [mean(ds) for ds in gains.values()]
        raw = mean(costs)
        loss = mean(normalized(a, r.span) for a, r in zip(costs, data, strict=True))
        results[name] = loss
        worst = max(0, -min(d for ds in gains.values() for d in ds))
        rows.append(
            (
                task,
                name,
                len(costs),
                loss,
                raw,
                sum(x > 0 for x in costs),
                saved,
                harmed,
                changed,
                worst,
                *(len(a) for a in severe),
                *(len(set(a)) for a in severe),
                mean(squared) if squared else "-",
            )
        )
        if name == "P":
            gain = mean(paired)
            trimmed = (sum(paired) - max(paired)) / 31
            tests = [
                gain >= Fraction(1, 1000),
                raw < mean(r.loss[T] for r in data),
                trimmed > 0,
                saved > harmed,
                len(set(severe[0])) >= len(set(severe[1])),
            ]
    tests.extend(results["P"] <= results[ref] for ref in ("U", "K", "Z4", "one", "two"))
    first = mean(normalized(r.first, r.span) for r in data)
    return rows, (
        task,
        results["T"] - first,
        gain,
        trimmed,
        *map(int, tests),
        int(all(tests)),
    )


def details(task, data):
    for p, v in product(range(2), repeat=2):
        group = [r for r in data if (r.prior, r.rich) == (p, v)]
        require(len(group) == 32, "setting count")
        direction = Counter(s.direction for r in group for s in r.slots)
        yield (
            task,
            p,
            v,
            direction[1],
            direction[0],
            direction[-1],
            sum(r.picked[P] != r.picked[T] for r in group),
            mean(r.regret(T) - r.regret(P) for r in group),
        )


def context(task, data, models):
    row = [task, *(x for m in models for x in (m["one"][0], *m["two"]))]
    for source in ("first", "native", "direct"):
        gaps = [getattr(r, source) for r in data]
        row.extend(
            [
                sum(x > 0 for x in gaps),
                mean(normalized(x, r.span) for x, r in zip(gaps, data, strict=True)),
            ]
        )
    worst = max(data, key=lambda r: r.regret(P) - r.regret(T))
    return (
        *row,
        worst.index,
        worst.prior,
        worst.rich,
        worst.loss[P] - worst.loss[T],
        worst.span,
    )


def verify_cost(task, costs, fresh):
    with (CUT / "costs.tsv").open() as stream:
        [reference] = [
            row
            for row in csv.DictReader(stream, delimiter="\t")
            if (row["task"], row["B"], row["method"]) == (task, "32", "T16")
        ]
    sums = [sum(values) for values in zip(*costs, strict=True)]
    for name, value in zip(
        ("visits", "rows", "model_steps", "rollout", "probes", "decision_ns"),
        sums,
        strict=True,
    ):
        if task == "D" and name == "model_steps":
            require(value == 0 and reference[name] == "-", "unexpected model steps")
        elif not fresh or name != "decision_ns":
            require(value == int(reference[name]), "work count mismatch " + name)
    require(int(reference["calls"]) == sums[1], "serial call count")
    return sums[-1]


def summary(folder, fresh=False):
    groups, costs = defaultdict(list), defaultdict(list)
    for task, *evidence, work, ns in read(folder, fresh):
        groups[task].append(decision(*evidence))
        costs[task].append([*work, ns])
    matrix, gates, settings, context_rows = [], [], [], []
    for task in ("L", "D"):
        data = groups[task]
        require(len(data) == 128, "missing decisions")
        models = [select(data, parity) for parity in range(2)]
        rows, gate = compare(task, data, models)
        matrix.extend(rows)
        gates.append(gate)
        settings.extend(details(task, data))
        context_rows.append(context(task, data, models))
        ns = verify_cost(task, costs[task], fresh)
        print(f"{task} sum of T16 median times in ns {ns}")
    return {
        "effects.tsv": table(
            "task method decisions normalized raw missing rescued harmed changed worst severe_gain severe_loss starts_gain starts_loss price_mse",
            matrix,
        ),
        "gates.tsv": table(
            "task ceiling gain drop_best margin raw deletion rescued severe parent K Z4 one two all",
            gates,
        ),
        "settings.tsv": table(
            "task prior rich positive equal negative changed gain", settings
        ),
        "context.tsv": table(
            "task even_one even_plus even_minus odd_one odd_plus odd_minus first_misses first_loss T_misses T_loss Z_misses Z_loss worst_index prior rich additional span",
            context_rows,
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, usage="review.py --records DIR [--fresh]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="verify reproduced decisions with new clocks",
    )
    args = parser.parse_args()
    try:
        for name, text in summary(args.records, args.fresh).items():
            require(
                (HERE / name).read_bytes() == text.encode("ascii"), "changed " + name
            )
    except (ValueError, OSError, EOFError) as error:
        parser.error(str(error))
    print("Verified 256 decisions, both folds, and all second-cut comparisons.")
