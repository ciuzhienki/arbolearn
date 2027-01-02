"""Compare four deployments that share the real episode until a policy disagreement."""

import csv
import lzma
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY.parents[2]), str(STUDY.parents[3] / "auxiliary")]
from evidence import checked, estimate, require, run, table
from packets.readout import review as roots

HEADER = (
    "panel,task,block,view,packet,start,step,root,old_play,new_play,position,delta,"
    "velocity,original,once,later,fixed,after_old,after_new"
)


class Effects(NamedTuple):
    old: float
    new: float

    @property
    def mean(self):
        return (self.old + self.new) / 2

    @property
    def size(self):
        return (abs(self.old) + abs(self.new)) / 2

    @property
    def flips(self):
        return min(self) < 0 < max(self)


class Fork(NamedTuple):
    trial: roots.Trial
    row: list
    first: Effects
    later: Effects

    @property
    def interaction(self):
        return self.first.new - self.first.old


def frame(t, record):
    position, delta, velocity = [tuple(map(float, x.split())) for x in record]
    for pair in (position, delta, velocity):
        require(len(pair) == 2 and all(map(math.isfinite, pair)), "invalid frame")
    if t.step == 1:
        require(delta == (0, 0), "nonzero reset displacement")
    if t.task == "pendulum":
        require(abs(math.hypot(*position) - 1) < 1e-6, "invalid rotation")
        require(delta[1] == velocity[1] == 0, "unexpected second coordinate")
        if t.step > 1:
            require(abs(delta[0] - 0.05 * velocity[0]) < 2e-7, "inconsistent motion")


def parse(t, row):
    require(
        len(row) == len(HEADER.split(",")) and int(row[6]) == t.step, "wrong fork step"
    )
    a, b, c, d = map(float, row[13:17])
    after_old, after_new = map(int, row[17:])
    require((a, d) == (t.before, t.after), "changed deployed policies")
    require(math.isfinite(b) and math.isfinite(c), "invalid return")
    require(after_old or a == c, "change without a later disagreement after Original")
    require(after_new or b == d, "change without a later disagreement after Fixed")
    if t.cross is None:
        require(not any(row[7:13]) and after_old == after_new == 0, "unexpected fork")
    else:
        require(
            tuple(map(int, row[7:10])) == (t.root, t.cross.old.play, t.cross.new.play),
            "different first recommendations",
        )
        frame(t, row[10:13])
        if t.task == "cart":
            require(
                all(t.step <= x <= 500 and x.is_integer() for x in (b, c)), "length"
            )
            require(
                (a == t.step) == (c == t.step) and (b == t.step) == (d == t.step),
                "inconsistent termination at fork",
            )
            ends = c, d
        else:
            require(max(b, c) <= 0, "positive cost return")
            ends = 200, 200
        for count, steps in zip((after_old, after_new), ends, strict=True):
            require(0 <= count <= steps - t.step, "invalid later count")

    first = Effects(b - a, d - c)
    later = Effects(c - a, d - b)
    require(abs(first.mean + later.mean - t.change) < 1e-9, "invalid attribution")
    return Fork(t, row, first, later)


def read(raw=None):
    payload = lzma.decompress(checked(STUDY, "forks.csv.xz"))
    if raw:
        require(Path(raw).read_bytes() == payload, "different process output")
    rows = csv.reader(payload.decode("ascii").splitlines())
    require(next(rows) == HEADER.split(","), "archive header")
    _, trials = roots.read()
    lookup = {(t.panel, t.task, t.block, t.view, t.width, t.start): t for t in trials}
    study = roots.experiment
    keys = product(
        study.PANELS, study.TASKS, study.BLOCKS, study.VIEWS, (2, 4), roots.INDEX
    )
    forks = []
    resets = {}
    for key, row in zip(keys, rows, strict=True):
        require(row[:6] == list(map(str, key)), ("misaligned row", key))
        t = lookup[key]
        forks.append(parse(t, row))
        if t.step == 1:
            reset = t.panel, t.task, t.block, t.start
            require(resets.setdefault(reset, row[10:13]) == row[10:13], "changed reset")
    return forks


def groups(data):
    for task, panel, width in product(
        roots.experiment.TASKS, roots.experiment.PANELS, (2, 4)
    ):
        yield (
            f"{task.title()} {panel.title()} {width}",
            [
                f
                for f in data
                if (f.trial.task, f.trial.panel, f.trial.width) == (task, panel, width)
            ],
        )


def sensitivity(data):
    for key, rows in groups(data):
        blocks = [
            [f for f in rows if f.trial.block == i] for i in roots.experiment.BLOCKS
        ]
        yield [
            key,
            sum(f.trial.step > 0 for f in rows),
            f"{fmean(f.first.mean for f in rows):+.2f}",
            f"{fmean(f.later.mean for f in rows):+.2f}",
            estimate([fmean(f.trial.change for f in block) for block in blocks]),
            f"{fmean(f.first.size for f in rows):.2f}",
            f"{fmean(f.later.size for f in rows):.2f}",
            estimate(
                [fmean(f.later.size - f.first.size for f in block) for block in blocks]
            ),
            f"{fmean(abs(f.interaction) for f in rows):.2f}",
        ]


def gap_losses(data):
    for key, rows in groups(data):
        closer = [
            f for f in rows if f.trial.cross and f.trial.new_gap < f.trial.old_gap
        ]
        lost = [f for f in closer if f.trial.change < 0]
        yield [
            key,
            len(closer),
            len(lost),
            f"{fmean(f.first.mean for f in lost):+.2f}" if lost else "-",
            f"{fmean(f.later.mean for f in lost):+.2f}" if lost else "-",
            sum(max(f.first) < 0 for f in lost),
            sum(max(f.later) < 0 for f in lost),
            sum(max(f.first) < 0 and max(f.later) < 0 for f in lost),
            sum(min(f.first) > 0 for f in lost),
            sum(f.first.flips for f in lost),
            sum(f.later.flips for f in lost),
        ]


def worst_cluster(data):
    def key(t):
        return t.panel, t.task, t.block, t.view, t.width, t.root

    worst = min(
        (f.trial for f in data if f.trial.cross), key=lambda t: t.change, default=None
    )
    for f in data:
        if worst and key(f.trial) == key(worst):
            yield [
                f.trial.start,
                f.trial.step,
                *(f"{float(x):.2f}" for x in f.row[13:17]),
                f"{f.first.mean:+.2f}",
                f"{f.later.mean:+.2f}",
                f"{f.trial.change:+.2f}",
                f"{f.interaction:+.2f}",
                "/".join(f.row[17:]),
            ]


def tables(data):
    yield table(
        [
            "Task, Panel, Width",
            "Forks",
            "First",
            "Later",
            "Δ ± SE",
            "First Size",
            "Later Size",
            "Size Difference ± SE",
            "Interaction Size",
        ],
        sensitivity(data),
    )
    yield table(
        [
            "Task, Panel, Width",
            "Lower",
            "Lost",
            "First",
            "Later",
            "F Down",
            "L Down",
            "Both",
            "F Up",
            "F Flip",
            "L Flip",
        ],
        gap_losses(data),
    )
    yield table(
        [
            "Start",
            "Step",
            "Original",
            "Once",
            "Later Only",
            "Fixed",
            "First",
            "Later",
            "Δ",
            "Interaction",
            "Changes",
        ],
        worst_cluster(data),
    )


def write_rows(data, out):
    out.writerow(
        [
            *HEADER.split(","),
            "readout",
            "old_gap",
            "new_gap",
            "first_on_old",
            "first_on_new",
            "later_after_old",
            "later_after_new",
            "first_mean",
            "later_mean",
            "interaction",
            "change",
        ]
    )
    for f in data:
        t = f.trial
        out.writerow(
            [
                *f.row,
                t.kind,
                t.old_gap,
                t.new_gap,
                *f.first,
                *f.later,
                f.first.mean,
                f.later.mean,
                f.interaction,
                t.change,
            ]
        )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
