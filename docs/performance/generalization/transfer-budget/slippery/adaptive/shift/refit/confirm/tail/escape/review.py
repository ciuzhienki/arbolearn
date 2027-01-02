"""Verify exit decisions, probe costs, and severe reset counts against Guard."""

import argparse
import csv
import lzma
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tail import review as base

PANELS = (1200, 1400)
RULES = ("move", "guard")
EXTRA = (
    "changed",
    "changed_reset",
    "recovered",
    "introduced",
    "changed_elsewhere",
    "left_to_up_losses",
    "severe_no_candidate",
    "severe_multiple",
)


class Decision(NamedTuple):
    commands: str
    probes: int
    scores: tuple[float, ...]
    clean_at_reset: int


def choose(command, exits, falls):
    a = int(command)
    if a == 4 or exits & (1 << a):
        return command
    clean = exits & ~falls
    return str(clean.bit_length() - 1) if clean.bit_count() == 1 else command


def trial(rows, menu, p, i, cap, errors, setup, audit):
    mask, inner = menu
    raw = base.take(rows, "escape", "guard", i, cap)
    base.require(len(raw) == 46, "guard row")
    probes = tuple(map(int, raw[:37]))
    exits, falls = raw[37:39]
    for text in (exits, falls):
        base.require(
            len(text) == 37 and not set(text) - set("0123456789abcdef"), "signal mask"
        )
    total = sum(probes)
    original = base.decode([0, *raw[39:]], mask, inner, p, cap, "guard", audit)
    clean = (int(exits[36], 16) & ~int(falls[36], 16)).bit_count()
    guard = Decision(original.commands, total, original.scores, clean)
    decision = []
    for s in base.LIVE:
        left, hit = int(exits[s], 16), int(falls[s], 16)
        if base.use_probes(errors, cap) or setup[s] >= 4:
            limit = cap // 2 + (11 if mask & (1 << s) else 0)
            base.require(4 <= probes[s] <= limit, "local probe cost")
            base.require(not setup[s] or hit, "missing calibration fall")
        else:
            base.require(probes[s] == left == hit == 0, "unexpected signal on Whole")
        decision.append(choose(guard.commands[s], left, hit))
    commands = "".join(decision)
    if commands == guard.commands:
        return guard, guard
    row = base.take(rows, "escape", "move")
    moved = base.decode([0, *row], mask, inner, p, cap, "move", audit)
    base.require(moved.commands == commands, "substitution")
    return Decision(moved.commands, total, moved.scores, clean), guard


class Crossings(base.Tails):
    def __init__(self):
        super().__init__()
        self.changed = self.reset_changes = self.recovered = self.introduced = 0
        self.elsewhere = self.left_up = self.none = self.multiple = 0

    def add(self, h, total, reference, left, right):
        super().add(h, total, reference, left, right)
        for a, b in zip(left, right, strict=True):
            self.changed += a.commands != b.commands
            self.reset_changes += a.commands[36] != b.commands[36]
            self.recovered += b.scores[3] < -1000 <= a.scores[3]
            self.introduced += a.scores[3] < -1000 <= b.scores[3]
            self.elsewhere += a.commands[:36] != b.commands[:36]
            self.left_up += (
                b.commands[36] == "3"
                and a.commands[36] == "0"
                and a.scores[0] - b.scores[0] < -1e-8
            )
            if a.scores[3] < -1000:
                self.none += a.clean_at_reset == 0
                self.multiple += a.clean_at_reset > 1

    def summary(self):
        base.require(
            self.severe[0] - self.severe[1] == self.introduced - self.recovered,
            "crossings",
        )
        return (
            *super().summary(),
            self.changed,
            self.reset_changes,
            self.recovered,
            self.introduced,
            self.elsewhere,
            self.left_up,
            self.none,
            self.multiple,
        )


def scopes(panel, law, cap, name):
    group = "noisy" if law >= 5 else "quieter"
    yield "all", "all", "both", "all"
    yield panel, "all", "both", "all"
    yield "all", "all", str(cap), "all"
    yield "all", str(law), str(cap), "all"
    yield "all", "all", "both", name
    yield "all", group, str(cap), "all"
    yield "all", group, "both", "all"
    yield "all", group, "both", name
    if law >= 5:
        yield "all", str(law), "both", "all"
        if cap == 96:
            yield panel, "noisy", "96", "all"
            yield "all", "noisy", "96", name
            yield panel, str(law), "96", "all"


def compare(audit_all=False):
    data = base.panels(
        audit_all, directory=HERE, ids=PANELS, tag="escape", rules=RULES, reader=trial
    )
    return base.compare(data, rules=RULES, groups_for=scopes, stats=Crossings)


def cases():
    for _, h, law, menus, choices in base.panels(False):
        for j, name in enumerate(base.MENUS):
            for i in range(base.TRIALS):
                low = choices[name, i, 96, "guard"]
                if low.scores[3] >= -1000:
                    continue
                high = choices[name, i, 768, "guard"]
                base.require(
                    law in (5, 6) and not menus[name][0] & (1 << 36), "prior menu"
                )
                base.require(
                    low.commands[36] == "2"
                    and high.commands[36] == "3"
                    and high.scores[5] == 0,
                    "prior reset",
                )
                yield h, i, j, law


def replay(rows):
    unique = ambiguous = evidence = 0
    counts = {5: 0, 6: 0}
    for row in rows:
        base.require(len(row) == 25 and row[0] == "prior", "prior replay")
        counts[int(row[4])] += 1
        high = base.take(rows, *row[:5], 768, 3)
        base.require(row[5:7] == ["96", "2"] and len(high) == 18, "prior costs")
        exits, falls = (int(x, 16) for x in row[7:9])
        down, left = tuple(map(int, row[-8:-4])), tuple(map(int, row[-4:]))
        base.require(
            down[0] == 2 and down[2:] == (14, 0) and left == (3, 0, 14, 0),
            "prior probes",
        )
        base.require(not exits & 4, "unexpected departure")
        base.require(15 <= int(high[-6]) <= 43 and high[-5] == "1", "high cap")
        unique += choose("2", exits, falls) == "3"
        ambiguous += not ((falls | exits) & 12)
        evidence += down[1] > 0
    base.require(
        counts == {5: 347, 6: 24} and (unique, ambiguous, evidence) == (353, 9, 275),
        "prior coverage",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="verify all scores by forward propagation"
    )
    parser.add_argument(
        "--cases",
        action="store_true",
        help="extract earlier losses for the diagnostic replay",
    )
    args = parser.parse_args()
    if args.cases:
        for case in cases():
            print(*case)
    else:
        with lzma.open(HERE / "prior.csv.xz", "rt") as prior:
            replay(csv.reader(prior))
        base.report(compare(args.all), EXTRA)
