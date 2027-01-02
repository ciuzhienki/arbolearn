"""Check within-cluster disagreement and transfer between independent fitted models."""

import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import pstdev

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY.parents[3]), str(STUDY.parents[4] / "auxiliary")]
from evidence import checked, estimate, require, run, table
from packets.readout.fork import review as replay

STUDY_DESIGN = replay.roots.experiment


@dataclass(slots=True)
class Point:
    fork: replay.Fork
    choice: int | None
    model: int | None
    state: tuple
    votes: tuple = (None, None)
    donors: int | None = None
    predictions: tuple = (None, None)

    @property
    def trial(self):
        return self.fork.trial

    @property
    def actions(self):
        pair = self.trial.cross
        return pair.old.play, pair.new.play

    @property
    def cohort(self):
        t = self.trial
        return t.task, t.view, t.width, tuple(sorted(self.actions))


def point(f):
    t = f.trial
    if not t.cross:
        return Point(f, None, None, ())
    old, new = t.cross.old.play, t.cross.new.play
    choice = old if max(f.first) < 0 else new if min(f.first) > 0 else None
    model = old if t.old_gap < t.new_gap else new if t.old_gap > t.new_gap else None
    state = tuple(map(float, (f.row[10] + " " + f.row[12]).split()))
    return Point(f, choice, model, state)


def compare(points):
    groups = defaultdict(list)
    for p in points:
        t = p.trial
        if t.cross:
            groups[t.panel, t.block, p.cohort, t.root, t.step, p.actions].append(p)
    for members in groups.values():
        labels = [p.choice for p in members if p.choice is not None]
        a, b = members[0].actions
        counts = labels.count(a), labels.count(b)
        states = {}
        for p in members:
            p.votes = counts
            if p.choice is not None:
                require(
                    states.setdefault(p.state, p.choice) == p.choice,
                    "identical recorded states with opposite preferences",
                )
    return groups


def nearest(query, training, scales):
    def distance(row):
        return sum(
            ((x - y) / s) ** 2 for x, y, s in zip(query.state, row.state, scales) if s
        )

    return min(training, key=distance)


def transfer(points):
    donors = defaultdict(list)
    targets = []
    for p in points:
        if p.trial.step != 1 or p.choice is None:
            continue
        if p.trial.panel == "confirmation":
            donors[p.cohort].append(p)
        else:
            require(p.trial.panel == "holdout", "unexpected panel")
            targets.append(p)
    scales = {
        key: tuple(
            pstdev(axis) for axis in zip(*(p.state for p in candidates), strict=True)
        )
        for key, candidates in donors.items()
    }
    for p in targets:
        candidates = donors[p.cohort]
        p.donors = len(candidates)
        if candidates:
            scale = scales[p.cohort]
            p.predictions = (
                nearest(p, candidates, scale[:2]),
                nearest(p, candidates, scale),
            )


def read(raw=None):
    checked(STUDY, "protocol.md")
    points = list(map(point, replay.read(raw)))
    groups = compare(points)
    transfer(points)
    return points, groups


def conflicts(groups):
    for task, view, panel in product(
        STUDY_DESIGN.TASKS, STUDY_DESIGN.VIEWS, STUDY_DESIGN.PANELS
    ):
        members = [
            rows
            for (name, _, cohort, *_), rows in groups.items()
            if name == panel and cohort[:2] == (task, view)
        ]
        rows = [p for group in members for p in group]
        decided = [p for p in rows if p.choice is not None]
        comparable = [m[0] for m in members if sum(m[0].votes) >= 2]
        mixed = [p for p in comparable if min(p.votes) > 0]
        yield [
            f"{task.title()} {view} {panel.title()}",
            len(rows),
            len(decided),
            len(comparable),
            len(mixed),
            len({p.trial.block for p in mixed}),
            sum(min(p.votes) for p in mixed),
            sum(p.model is not None and p.choice != p.model for p in decided),
            sum(p.model is None for p in decided),
        ]


def accuracy(points):
    for task, view in product(STUDY_DESIGN.TASKS, STUDY_DESIGN.VIEWS):
        reset = [
            p
            for p in points
            if (p.trial.task, p.trial.view, p.trial.panel, p.trial.step)
            == (task, view, "holdout", 1)
        ]
        covered = [p for p in reset if p.donors]
        blocks = defaultdict(list)
        hits = [0, 0]
        for p in covered:
            position, full = p.predictions
            old = int(position.choice == p.choice)
            new = int(full.choice == p.choice)
            hits[0] += old
            hits[1] += new
            blocks[p.trial.block].append(new - old)
        changes = [v for block in blocks.values() for v in block]
        ratios = [100 * sum(values) / len(values) for values in blocks.values()]
        yield [
            f"{task.title()} {view}",
            len(reset),
            sum(p.choice is not None for p in reset),
            len(covered),
            len(blocks),
            *hits,
            changes.count(1),
            changes.count(-1),
            estimate(ratios) if len(ratios) > 1 else "-",
        ]


def tables(data):
    points, groups = data
    yield table(
        [
            "Task, View, Panel",
            "Forks",
            "Decided",
            "Groups",
            "Split",
            "Blocks",
            "Minimum Misses",
            "Model Misses",
            "Model Ties",
        ],
        conflicts(groups),
    )
    yield table(
        [
            "Task and View",
            "Reset",
            "Decided",
            "Covered",
            "Blocks",
            "Position",
            "With Velocity",
            "Gains",
            "Losses",
            "Δ ± SE",
        ],
        accuracy(points),
    )


def write_rows(data, out):
    points, _ = data
    out.writerow(
        [
            *replay.HEADER.split(","),
            "old_gap",
            "new_gap",
            "preferred",
            "model",
            "old_votes",
            "new_votes",
            "donors",
            "position_block",
            "position_start",
            "position_action",
            "full_block",
            "full_start",
            "full_action",
        ]
    )
    for p in points:
        neighbors = []
        for donor in p.predictions:
            neighbors.extend(
                (donor.trial.block, donor.trial.start, donor.choice)
                if donor
                else (None, None, None)
            )
        out.writerow(
            [
                *p.fork.row,
                p.trial.old_gap,
                p.trial.new_gap,
                p.choice,
                p.model,
                *p.votes,
                p.donors,
                *neighbors,
            ]
        )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
