"""Replay crossed root decisions and locate the first differing action per start."""

import csv
import lzma
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, median
from typing import NamedTuple

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY.parents[1]), str(STUDY.parents[2] / "auxiliary")]
from evidence import checked, require, run, table
from packets import review as experiment

VERSIONS = ("original", "fixed")
HEADER = "task,block,view,packet,root,feature,actions,visits,q,scale,play,replay,first"
CASES = ("Visits", "Q", "Joint", "Either", "Third")
INDEX = range(32)


def source(folder):
    """Preserve the four original CSVs under one header with two extra keys."""
    out = bytearray(f"panel,version,{HEADER}\n".encode())
    for panel, version in product(experiment.PANELS, VERSIONS):
        with (Path(folder) / f"{version}-{panel}.csv").open("rb") as stream:
            require(stream.readline() == f"{HEADER}\n".encode(), "wrong CSV header")
            prefix = f"{panel},{version},".encode()
            for line in stream:
                out.extend(prefix + line)
    return bytes(out)


class Root(NamedTuple):
    feature: int
    actions: tuple
    visits: tuple
    q: tuple
    scale: float
    play: int
    first: tuple


def pick(counts, values):
    # Equal priors, no noise, and the standardized transform. Compare the stored Q directly. An exact tie keeps the earlier slot.
    require(counts.actions == values.actions, "mismatched action order")
    scores = values.q if values.scale else (0.0,) * len(values.q)
    winner = max(range(len(scores)), key=lambda i: (counts.visits[i], scores[i]))
    return counts.actions[winner]


def parse(task, row):
    feature, actions, visits, q, scale, play, replay, first = row
    actions = tuple(map(int, actions.split()))
    visits = tuple(map(int, visits.split()))
    q = tuple(map(float, q.split()))
    scale = float(scale)
    first = tuple(map(int, first.split()))
    require(0 <= int(feature) < 4096, "bad training anchor")
    require(0 < len(actions) == len(set(actions)) == len(visits) == len(q), "menu")
    require(set(actions) <= set(range(experiment.TASKS[task])), "illegal action")
    require(min(visits) > 0 and all(map(math.isfinite, q)), "incomplete evidence")
    require(math.isfinite(scale) and scale >= 0, "invalid scale")
    require(len(first) == 32 and min(first) >= 0, "incomplete arrivals")
    root = Root(int(feature), actions, visits, q, scale, int(play), first)
    return root, int(replay)


def load(raw):
    payload = lzma.decompress(checked(STUDY, "roots.csv.xz"))
    if raw:
        require(source(raw) == payload, "different process output")
    rows = csv.reader(payload.decode("ascii").splitlines())
    require(next(rows) == f"panel,version,{HEADER}".split(","), "archive header")
    expected = product(
        experiment.PANELS,
        VERSIONS,
        experiment.TASKS,
        experiment.BLOCKS,
        experiment.VIEWS,
        (1, 2, 4),
        INDEX,
    )
    records = defaultdict(list)
    rust_errors = python_errors = 0
    for key, fields in zip(expected, rows, strict=True):
        require(fields[:7] == list(map(str, key)), ("misaligned row", key))
        root, replay = parse(key[2], fields[7:])
        rust_errors += replay != root.play
        python_errors += pick(root, root) != root.play
        records[key[:-1]].append(root)
    require(
        rust_errors == python_errors == 0,
        ("replay mismatches", rust_errors, python_errors),
    )
    return records


def arrivals(rows, published):
    """Validate recorded first arrivals against the independent deployment log."""
    paths = [{} for _ in INDEX]
    for s, r in enumerate(rows):
        require(r.play == published["actions"][s], "changed action")
        require(sum(r.visits) == published["visits"][s], "wrong visit count")
        tied = r.visits.count(max(r.visits)) > 1
        require(tied == published["ties"][s], "wrong lead tie")
        seen = sum(t > 0 for t in r.first)
        visits = published["occupancy"][s]
        require(seen <= visits and bool(seen) == bool(visits), "unreachable root")
        for i, step in enumerate(r.first):
            if step:
                require(
                    step <= published["steps"][i] and step not in paths[i],
                    "invalid step",
                )
                paths[i][step] = s
    for path, state in zip(paths, published["resets"], strict=True):
        require(path.get(1) == state, "changed initial cluster")
    return paths


class Cross(NamedTuple):
    old: Root
    new: Root
    visits: int
    value: int

    @property
    def kind(self):
        a, b = self.old.play, self.new.play
        if a == b:
            return "Stable" if self.visits == self.value == a else "Masked"
        if self.visits not in (a, b) or self.value not in (a, b):
            return "Third"
        if self.visits == b:
            return "Either" if self.value == b else "Visits"
        return "Q" if self.value == b else "Joint"


class Trial(NamedTuple):
    panel: str
    task: str
    view: str
    width: int
    block: int
    start: int
    reset: int
    step: int
    root: int | None
    cross: Cross | None
    old_gap: float | None
    new_gap: float | None
    before: float
    after: float

    @property
    def change(self):
        return self.after - self.before

    @property
    def kind(self):
        return self.cross.kind if self.cross else "None"


def divergence(a, b, changed):
    def first(path):
        return min(((t, s) for t, s in path.items() if s in changed), default=(0, None))

    t, s = first(a)
    require(first(b) == (t, s), "different first divergence")

    def prefix(path):
        return {i: x for i, x in path.items() if not t or i <= t}

    require(prefix(a) == prefix(b), "different arrivals before the first change")
    return t, s


def read(raw=None):
    records = load(raw)
    groups = defaultdict(list)
    trials = []
    for key, (serial, x, y) in experiment.read().items():
        task, view, width, panel, block = key

        reference = records[panel, "original", task, block, view, 1]
        if width == 2:
            require(
                reference == records[panel, "fixed", task, block, view, 1],
                "serial evidence changed",
            )
            arrivals(reference, serial)
            require(len({r.feature for r in reference}) == 32, "duplicate feature")
        old, new = (
            records[panel, version, task, block, view, width] for version in VERSIONS
        )
        swaps = []
        for ref, a, b in zip(reference, old, new, strict=True):
            require(ref.feature == a.feature == b.feature, "cluster mismatch")
            require(ref.actions == a.actions == b.actions, "action mismatch")
            swaps.append(Cross(a, b, pick(b, a), pick(a, b)))
        groups[task, view, width].extend(swaps)
        changed = {s for s, c in enumerate(swaps) if c.old.play != c.new.play}
        paths = zip(arrivals(old, x), arrivals(new, y), strict=True)
        for i, (p, q) in enumerate(paths):
            t, s = divergence(p, q, changed)
            if s is None:
                for field in ("returns", "steps"):
                    require(
                        x[field][i] == y[field][i],
                        "different outcome without a policy change",
                    )
            trials.append(
                Trial(
                    panel,
                    task,
                    view,
                    width,
                    block,
                    i,
                    x["resets"][i],
                    t,
                    s,
                    None if s is None else swaps[s],
                    None if s is None else x["gaps"][s],
                    None if s is None else y["gaps"][s],
                    x["returns"][i],
                    y["returns"][i],
                )
            )
    return groups, trials


def mechanisms(groups):
    def summary(name, rows):
        counts = Counter(c.kind for c in rows)
        changed = sum(counts[k] for k in CASES)
        return [
            name,
            sum(counts.values()),
            changed,
            *(counts[k] for k in CASES),
            counts["Masked"],
        ]

    for (task, view, width), rows in groups.items():
        yield summary(f"{task.title()} {view} {width}", rows)
    yield summary("Total", (row for rows in groups.values() for row in rows))


def outcomes(trials):
    for task, mode in product(experiment.TASKS, ("None", *CASES)):
        hits = [t for t in trials if t.task == task and t.kind == mode]
        changes = [t.change for t in hits]
        if hits:
            closer = [t for t in hits if t.cross and t.new_gap < t.old_gap]
            yield [
                task.title(),
                mode,
                len(hits),
                sum(t.step == 1 for t in hits),
                f"{median(t.step for t in hits):g}" if mode != "None" else "-",
                sum(x > 0 for x in changes),
                changes.count(0),
                sum(x < 0 for x in changes),
                f"{len(closer)} ({sum(t.change < 0 for t in closer)})"
                if mode != "None"
                else "-",
                f"{fmean(changes):+.2f}",
                f"{min(changes):+.2f}",
            ]


def worst(trials):
    for task, view in product(experiment.TASKS, experiment.VIEWS):
        subset = (t for t in trials if t.task == task and t.view == view)
        r = min(subset, key=lambda t: t.change)
        c = r.cross
        yield [
            f"{task.title()} {view}",
            r.panel.title(),
            r.width,
            r.block,
            r.start,
            r.step or "-",
            r.root if r.root is not None else "-",
            r.kind,
            f"{c.old.play}/{c.visits}/{c.value}/{c.new.play}" if c else "-",
            f"{r.before:.2f}",
            f"{r.after:.2f}",
            f"{r.change:+.2f}",
        ]


def tables(data):
    groups, trials = data
    yield table(
        ["Task, View, Width", "Roots", "Changed", *CASES, "Masked"],
        mechanisms(groups),
    )
    yield table(
        [
            "Task",
            "First Difference",
            "Starts",
            "At Reset",
            "Median Step",
            "Wins",
            "Same",
            "Losses",
            "Lower Gap (Losses)",
            "Mean Δ",
            "Worst Δ",
        ],
        outcomes(trials),
    )
    yield table(
        [
            "Task and View",
            "Panel",
            "Width",
            "Block",
            "Start",
            "Step",
            "Root",
            "Class",
            "Actions",
            "Original",
            "Fixed",
            "Change",
        ],
        worst(trials),
    )


def write_rows(data, out):
    _, trials = data
    extra = [
        "feature",
        "actions",
        "old_visits",
        "new_visits",
        "old_q",
        "new_q",
        "old_scale",
        "new_scale",
        "old_play",
        "swap_visits",
        "swap_q",
        "new_play",
        "old_gap",
        "new_gap",
    ]
    out.writerow([*Trial._fields[:9], "class", *extra, "original", "fixed", "change"])
    for trial in trials:
        detail = [""] * len(extra)
        if c := trial.cross:
            old, new = c.old, c.new
            detail = [
                old.feature,
                *(
                    " ".join(map(str, values))
                    for values in (old.actions, old.visits, new.visits, old.q, new.q)
                ),
                old.scale,
                new.scale,
                old.play,
                c.visits,
                c.value,
                new.play,
                trial.old_gap,
                trial.new_gap,
            ]
        out.writerow(
            [*trial[:9], trial.kind, *detail, trial.before, trial.after, trial.change]
        )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
