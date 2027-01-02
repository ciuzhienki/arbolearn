"""Generate the registered panels and select schedules using development alone."""

import argparse
import csv
import hashlib
import itertools
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
HORIZONS = (128, 512, 2048)
RULES = ("Newton", "Posterior", "Midpoint", "Jacobi")
STARTS = ("Zero", "Terminal", "Prior")
TARGETS = ("strict", "policy")
ROUNDS = (*range(13), 16, 24, 32)
COUNTS = {"development": 32, "validation": 64, "blind": 256}
SETS = {
    "validation": "7bb532f45d1d424c1233dcd246c294fee18f37a25e4da2ccbddef1e9326b0e9c",
    "blind": "913de23af1c3224c911e9ae1f986568bc9659b4c6231a039ca01a75b78172e28",
}
HELD = {
    "holdout.rs": "1108ebdcc580dc12aa5b2f9e484e4eb5a268fdc063b81f4ca7a1c281d75c9190",
    "held.md": "9630a7f9ac58742e45e194f97c1ae72591a726453742a91b18e83d82d9b4c047",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def checked(name, expected):
    raw = (HERE / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, name)
    return raw


def reserved(panel):
    raw = checked(panel + ".txt", SETS[panel])
    labels = [int(s) for s in raw.decode("ascii").splitlines()]
    require(
        len(labels) == len(set(labels)) == 2048
        and all(32 <= x < 2**64 for x in labels),
        panel,
    )
    return labels


def seeds(panel):
    if panel == "development":
        return list(range(32))
    labels = reserved(panel)
    if panel == "blind":
        for name, digest in HELD.items():
            checked(name, digest)
        require(set(reserved("validation")).isdisjoint(labels), "overlap")
    return labels[: COUNTS[panel]]


class Plan(NamedTuple):
    rule: str
    start: str
    stride: int
    rounds: int

    @classmethod
    def read(cls, row):
        return cls(row["rule"], row["start"], int(row["stride"]), int(row["rounds"]))

    def canonical(self):
        return self if self.rounds else self._replace(rule=RULES[0])

    @property
    def passes(self):
        return self.rounds + 1 + (self.start == "Prior")

    def depth(self, h):
        d = 2 * ((h // self.stride).bit_length() - 1) - 1
        prior = self.start == "Prior"
        step = self.stride + (1 if self.rule == "Jacobi" else d + 2)
        return (1 + prior) * (self.stride + d) + 1 + self.rounds * step

    def eligible(self, h):
        return self.passes <= 12 and self.depth(h) * 2 <= h

    def rank(self, h, failed):
        return (
            failed,
            not self.eligible(h),
            self.depth(h),
            self.passes,
            self.stride,
            STARTS.index(self.start),
            self.rounds,
        )


def grid(h):
    for stride in (1, 4, 8, 16, 64):
        count = h // stride
        if count > 256:
            continue
        for start, k in itertools.product(STARTS, ROUNDS):
            if k < count:
                for rule in RULES if k else RULES[:1]:
                    yield Plan(rule, start, stride, k)


def selected(path):
    choices = {}
    valid = {h: set(grid(h)) for h in HORIZONS}
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            h = int(row["horizon"])
            p = Plan.read(row)
            key = (h, row["target"], p.rule)
            require(key not in choices and p.canonical() in valid[h], key)
            require(
                int(row["depth"]) == p.depth(h) and int(row["passes"]) == p.passes, key
            )
            choices[key] = p
    require(
        set(choices) == set(itertools.product(HORIZONS, TARGETS, RULES)),
        "incomplete selection",
    )
    return choices


def schedules(choices):
    if choices is None:
        return {h: list(grid(h)) for h in HORIZONS}
    return {
        h: list(
            dict.fromkeys(
                choices[h, target, rule].canonical()
                for target in TARGETS
                for rule in RULES
            )
        )
        for h in HORIZONS
    }


def cases(panel, lower=0, upper=None):
    if upper is None:
        upper = COUNTS[panel]
    require(0 <= lower < upper <= COUNTS[panel], "invalid label range")
    yield from itertools.product(
        range(lower, upper), range(3 if panel == "blind" else 2), HORIZONS, (4, 64)
    )


def inputs(panel, selection, lower, upper):
    require(
        (panel == "development") == (selection is None),
        "supply choices on held panels only",
    )
    labels = seeds(panel)
    plans = schedules(None if selection is None else selected(selection))
    for label, family, h, inverse in cases(panel, lower, upper):
        print(label, family, labels[label], h, inverse, len(plans[h]))
        for p in plans[h]:
            print(*p)


def case(row):
    return tuple(int(row[key]) for key in ("label", "family", "horizon", "inverse"))


def observations(panel, records, choices):
    plans = schedules(choices)
    with (records / "plans.tsv").open() as source:
        data = csv.DictReader(source, delimiter="\t")
        for key in cases(panel):
            for p in plans[key[2]]:
                row = next(data, None)
                require(
                    row is not None
                    and None not in row
                    and case(row) == key
                    and Plan.read(row) == p,
                    (key, p),
                )
                require(
                    int(row["depth"]) == p.depth(key[2])
                    and int(row["passes"]) == p.passes,
                    (key, p),
                )
                require(
                    row["strict"] in ("0", "1") and row["policy"] in ("0", "1"),
                    (key, p),
                )
                yield key, p, row
        require(next(data, None) is None, "unexpected extra schedules")


def pick(records, stream):
    failures = defaultdict(set)
    for (label, _, h, _), p, row in observations("development", records, None):
        for target in TARGETS:
            if row[target] == "0":
                failures[h, target, p].add(label)
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "horizon",
            "target",
            "rule",
            "start",
            "stride",
            "rounds",
            "failed",
            "passes",
            "depth",
        ]
    )
    for h, target, rule in itertools.product(HORIZONS, TARGETS, RULES):
        options = [
            p._replace(rule=rule) for p in grid(h) if p.rule == rule or p.rounds == 0
        ]
        _, winner = min(
            (p.rank(h, len(failures[h, target, p.canonical()])), p) for p in options
        )
        writer.writerow(
            [
                h,
                target,
                *winner,
                len(failures[h, target, winner.canonical()]),
                winner.passes,
                winner.depth(h),
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    batch = subs.add_parser("inputs")
    batch.add_argument("panel", choices=COUNTS)
    batch.add_argument("--selection", type=Path)
    batch.add_argument("--lower", type=int, default=0)
    batch.add_argument("--upper", type=int)
    choose = subs.add_parser("select")
    choose.add_argument("records", type=Path)
    args = parser.parse_args()
    if args.action == "select":
        pick(args.records, sys.stdout)
    else:
        inputs(args.panel, args.selection, args.lower, args.upper)


if __name__ == "__main__":
    main()
