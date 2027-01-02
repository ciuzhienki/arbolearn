"""Check independent action contrasts and compare their frozen deployment rules."""

import csv
import lzma
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY.parents[1]), str(STUDY.parents[2] / "auxiliary")]
from evidence import STARTS, checked, estimate, require, run, table
from packets import review as packets

ARMS = ("original", "fixed", "positive", "confirmed")
HEADER = (
    "panel",
    "task",
    "block",
    "view",
    "packet",
    "old",
    "new",
    "train",
    "left",
    "right",
    *ARMS,
)


class Edge(NamedTuple):
    old: int
    new: int
    g: float
    u: float | None
    v: float | None

    @property
    def covered(self):
        return self.u is not None and self.v is not None

    @property
    def reversed(self):
        return self.covered and (
            (self.g > 0 and self.u < 0 and self.v < 0)
            or (self.g < 0 and self.u > 0 and self.v > 0)
        )

    @property
    def confirmed(self):
        return self.g > 0 and self.covered and self.u > 0 and self.v > 0

    def choices(self):
        return (
            self.old,
            self.new,
            self.new if self.g > 0 else self.old,
            self.new if self.confirmed else self.old,
        )

    def errors(self):
        return (self.g - self.u) * (self.g - self.v), (self.u - self.v) ** 2 / 2


class Batch(NamedTuple):
    changed: list
    scores: dict


def vector(text, missing=False):
    values = tuple(
        None if missing and item == "x" else float(item) for item in text.split()
    )
    require(all(x is None or math.isfinite(x) for x in values), "nonfinite vector")
    return values


def parse(key, row, previous, signals, outcomes):
    panel, task, block, view, _ = key
    require(
        len(row) == len(HEADER) and row[:5] == list(map(str, key)),
        ("misaligned row", key),
    )
    _, a, b = previous
    old, new = [list(map(int, x.split())) for x in row[5:7]]
    require((old, new) == (a["actions"], b["actions"]), "changed action tables")
    edges = []
    for s, values in enumerate(
        zip(
            old,
            new,
            vector(row[7]),
            vector(row[8], True),
            vector(row[9], True),
            strict=True,
        )
    ):
        e = Edge(*values)
        expected = a["gaps"][s] - b["gaps"][s]
        require(
            math.isclose(e.g, expected, rel_tol=0, abs_tol=1e-10)
            and (e.g > 0, e.g < 0) == (expected > 0, expected < 0),
            "different training gap",
        )
        if e.old == e.new:
            require(e.g == e.u == e.v == 0, "nonzero contrast for unchanged actions")
        else:
            # Canonical orientation also checks pairs that swap order across widths.
            pair = panel, task, block, view, s, tuple(sorted((e.old, e.new)))
            sign = 1 if e.old < e.new else -1
            contrasts = tuple(None if x is None else sign * x for x in (e.g, e.u, e.v))
            require(
                signals.setdefault(pair, contrasts) == contrasts,
                "inconsistent stream contrasts",
            )
        edges.append(e)

    scores = {}
    policies = zip(*(e.choices() for e in edges), strict=True)
    for name, policy, field in zip(ARMS, policies, row[10:], strict=True):
        rewards = vector(field)
        require(len(rewards) == STARTS, "wrong number of paired returns")
        if task == "cart":
            require(
                all(x.is_integer() and 1 <= x <= 500 for x in rewards),
                "invalid Cart return",
            )
        else:
            require(max(rewards) <= 0, "positive cost return")
        identity = panel, task, block, view, policy
        require(
            outcomes.setdefault(identity, rewards) == rewards,
            "different returns for identical policies",
        )
        scores[name] = rewards
    return Batch([e for e in edges if e.old != e.new], scores)


def read(raw=None):
    checked(STUDY, "protocol.md")
    payload = lzma.decompress(checked(STUDY, "validation.csv.xz"))
    if raw:
        require(Path(raw).read_bytes() == payload, "different process output")
    previous = packets.read()
    rows = csv.reader(payload.decode("ascii").splitlines())
    require(tuple(next(rows)) == HEADER, "archive header")
    keys = product(packets.PANELS, packets.TASKS, packets.BLOCKS, packets.VIEWS, (2, 4))
    signals, outcomes, data = {}, {}, {}
    for key, row in zip(keys, rows, strict=True):
        panel, task, block, view, width = key
        prior = previous[task, view, width, panel, block]
        data[key] = parse(key, row, prior, signals, outcomes)
    return data


def groups(data):
    for task, panel, width in product(packets.TASKS, packets.PANELS, (2, 4)):
        yield (
            f"{task.title()} {panel.title()} {width}",
            [
                {view: data[panel, task, block, view, width] for view in packets.VIEWS}
                for block in packets.BLOCKS
            ],
        )


def contrast(blocks, name, reference):
    means = []
    pairs = []
    for i, block in enumerate(blocks):
        rows = [
            (a - b, view, i, j)
            for view, batch in block.items()
            for j, (a, b) in enumerate(
                zip(batch.scores[name], batch.scores[reference], strict=True)
            )
        ]
        means.append(fmean(delta for delta, *_ in rows))
        pairs.extend(rows)
    worst, view, i, j = min(pairs, key=lambda row: row[0])
    return [
        estimate(means),
        sum(row[0] > 0 for row in pairs),
        sum(row[0] < 0 for row in pairs),
        f"{worst:+.2f}",
        f"{view} {i} {j}",
    ]


def against_original(data):
    for label, blocks in groups(data):
        cells = []
        for arm in ARMS[1:]:
            delta, _, losses, worst, _ = contrast(blocks, arm, "original")
            cells.append(f"{delta} / {losses} / {worst}")
        yield [label, *cells]


def fraction(n, d):
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "-"


def diagnostics(data):
    for label, blocks in groups(data):
        changed = [
            e for block in blocks for batch in block.values() for e in batch.changed
        ]
        both = [e for e in changed if e.covered]
        errors = [e.errors() for e in both]
        yield [
            label,
            fraction(len(both), len(changed)),
            fraction(sum(e.reversed for e in both), sum(e.g != 0 for e in both)),
            f"{fmean(v[0] for v in errors):.4f}" if both else "-",
            f"{fmean(v[1] for v in errors):.4f}" if both else "-",
            sum(e.g > 0 for e in changed),
            sum(e.confirmed for e in both),
        ]


def tables(data):
    key = "Task, Panel, Width"
    yield table(
        [
            key,
            "Confirmed − Positive ± SE",
            "Wins",
            "Losses",
            "Worst",
            "View, Block, Start",
        ],
        (
            [name, *contrast(rows, "confirmed", "positive")]
            for name, rows in groups(data)
        ),
    )
    yield table(
        [
            key,
            "Covered",
            "Both Reversed",
            "Squared Difference",
            "Noise",
            "Positive",
            "Confirmed",
        ],
        diagnostics(data),
    )
    yield table([key, "Fixed", "Positive", "Confirmed"], against_original(data))


def write_rows(data, out):
    out.writerow(
        [
            *HEADER[:5],
            "start",
            *ARMS,
            "confirmed_minus_positive",
            "fixed_minus_original",
            "positive_minus_original",
            "confirmed_minus_original",
        ]
    )
    for key, batch in data.items():
        for start, rewards in enumerate(
            zip(*(batch.scores[k] for k in ARMS), strict=True)
        ):
            original, fixed, positive, confirmed = rewards
            out.writerow(
                [
                    *key,
                    start,
                    *rewards,
                    confirmed - positive,
                    fixed - original,
                    positive - original,
                    confirmed - original,
                ]
            )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
