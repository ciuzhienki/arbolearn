"""Read every decision, validate the plan, and choose the family baselines."""

import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from build import digest
from oracle import solve
from plan import BUDGETS, FIXED, MODES, PRIORS, Job


def require(condition, info):
    if not condition:
        raise ValueError(info)


@dataclass
class Run:
    action: int
    visits: int
    rows: int
    moves: int
    probes: int
    reason: str
    root: tuple
    ns: tuple

    @property
    def plays(self):
        return self.moves + self.probes

    @property
    def time(self):
        return sum(self.ns)


@dataclass
class Case:
    job: Job
    width: int
    labels: dict
    runs: dict
    prep: int
    oracle: int

    def value(self, action, last=False):
        return self.labels[action][int(last)][0]

    def regret(self, action, last=False):
        return (
            max(self.value(a, last) for a in self.labels) - self.value(action, last)
        ) / self.width


def edges(raw, labels, n, width):
    summary = []
    for entry in raw.split(";"):
        a, visits, word = entry.split(",")
        if word:
            require(len(word) == 16, "short Q")
            q = struct.unpack(">d", bytes.fromhex(word))[0]
            require(math.isfinite(q) and -1e-10 <= q <= width + 1e-10, "invalid Q")
        require(int(visits) >= 0 and (word or int(visits) == 0), "unvalued visits")
        summary.append((int(a), int(visits), word))
    require([x[0] for x in summary] == list(labels), "missing or reordered moves")
    require(sum(x[1] for x in summary) == n, "visit mismatch")
    return tuple(summary)


def parse(raw, group):
    text = raw.decode("ascii")
    require(text.endswith("\n") and "\r" not in text, "incomplete stage")
    deterministic = bytearray()
    lines = iter(text.splitlines())

    def take(tag, key, n):
        line = next(lines, "").split("\t")
        require(len(line) == n and line[:2] == [tag, key], (tag, key))
        deterministic.extend(("\t".join(line[:-2]) + "\n").encode())
        require(all(int(t) > 0 for t in line[-2:]), "nonpositive interval")
        return line

    cases = []
    for job in group:
        _, _, data, raw_labels, prep, offline = take("case", job.name, 6)
        require(data == job.data, "wrong start")
        width, direct, labels = solve(data)
        expected = [(a, r.first[0], r.last[0]) for a, r in labels.items()]
        actual = [
            tuple(map(float, entry.split(","))) for entry in raw_labels.split(";")
        ]
        require(actual == expected and len(actual) >= 2, ("scoring", job.name))
        runs = {}
        for task in job.tasks:
            row = take("run", job.name, 12)
            require(row[2] == task, ("task", job.name, task))
            rule, mode, b, p = task.split(":")
            b, p = int(b), int(p)
            a, n, rows, m, h = map(int, row[3:8])
            why, root = row[8:10]
            require(a in labels and min(m, h) >= 0, "illegal move or cost")
            if rule == "Z":
                require(
                    (a, n, rows, m, why, root) == (direct[p][0], 0, 1, 0, "direct", ""),
                    "direct",
                )
                summary = ()
            else:
                require(0 < n <= b and 0 < rows <= n + 1, "visit or row budget")
                require(why == "solved" or (why == "budget" and n == b), "stop")
                summary = edges(root, direct[p], n, width)
            if not p or job.family == "B":
                require(h == 0, "unexpected probe")
            else:
                require(len(labels) <= h <= 8 * rows, "prior probes")
            runs[rule, mode, b, p] = Run(
                a, n, rows, m, h, why, summary, tuple(map(int, row[-2:]))
            )
        cases.append(Case(job, width, labels, runs, int(prep), int(offline)))
    require(next(lines, None) is None, "extra records")
    return cases, digest(deterministic)


def select(cases):
    """Exact rational means. Rolit scores are integers and bargaining uses exact binary fractions."""
    chosen, anchors = {}, {}
    lines = ["family\tmethod\tmean_regret\tnative_regret\tchosen"]
    for family in "RB":
        group = [c for c in cases if c.job.family == family]
        require(len(group) == 8, "selection count")
        scores = {}
        for method in FIXED:
            total = native = Fraction()
            for c, mode, b, p in product(group, MODES, BUDGETS, PRIORS):
                action = c.runs[method, mode, b, p].action
                loss = (
                    Fraction(max(c.value(a) for a in c.labels) - c.value(action))
                    / c.width
                )
                total += loss * (2 if mode == "N" else 1)
                if mode == "N":
                    native += loss
            scores[method] = (total / 192, native / 32)
        chosen[family] = min(FIXED, key=lambda m: scores[m][0])
        anchors[family] = float(scores["T16"][1])
        require(anchors[family] > 0, f"zero H in {family}")
        for m, (loss, native) in scores.items():
            lines.append(
                f"{family}\t{m}\t{float(loss):.10f}\t{float(native):.10f}\t{int(m == chosen[family])}"
            )
    return chosen, anchors, "\n".join(lines) + "\n"
