"""Rebuild the local spending rule and report paired effects by history."""

import argparse
import csv
import lzma
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]

from paired import COSTS, SCORES, Comparison, outcomes, totals
from policies import CAPS, LIVE, check_menu, decode, require
from spending import use_probes

PANELS = (800, 1000)
TRIALS = 12
LAWS = (1.0, 0.99, 0.97, 0.95, 0.90, 0.70, 1 / 3)
MENUS = ("none", "positive", "complete")
RULES = ("guard", "revised", "adaptive")


def take(rows, *tags):
    prefix = list(map(str, tags))
    row = next(rows, None)
    require(row and row[: len(prefix)] == prefix, f"expected {prefix}")
    return row[len(prefix) :]


def replay(rows):
    for h, index in [(443, 10), (444, 1), (449, 4), (493, 6), (629, 8)]:
        for menu in [1] if h == 443 else range(3):
            for command in range(4):
                fields = take(rows, "replay", h, index, menu, command)
                row = tuple(map(int, fields))
                right = command == 1
                require(row[0] == (8 - (h == 629)) * right, "setup falls")
                require(row[1:4] == (1, 0, 0), "whole visits or falls")
                require(row[4:7] == (1 if right else 14, right, right), "probes")
                visited = command in (2, 0 if h < 449 else 1)
                require(row[7:10] == (visited, 0, 0), "adaptive visits or falls")
                require(row[10:] == (0, 5, 0, 1, 2), "discard, fallback or choice")
    require(next(rows, None) is None, "extra replays")


def trial(rows, menu, p, i, cap, errors, falls, audit):
    mask, inner = menu
    row = take(rows, "tail", "adaptive", i, cap)
    probes = tuple(map(int, row[:37]))
    for s in LIVE:
        limit = cap // 2 + (11 if mask & (1 << s) else 0)
        require(4 <= probes[s] <= limit, "probe cost at state")
    adaptive = decode([sum(probes), *row[37:]], mask, inner, p, cap, "adaptive", audit)
    if use_probes(errors, cap):
        return adaptive, adaptive, adaptive
    base = decode(
        [0, *take(rows, "tail", "whole")], mask, inner, p, cap, "whole", audit
    )
    commands = "".join((adaptive if falls[s] >= 4 else base).commands[s] for s in LIVE)
    cost = sum(probes[s] for s in LIVE if falls[s] >= 4)
    guard = next((a for a in (base, adaptive) if commands == a.commands), None)
    if guard is None:
        guard = decode(
            [0, *take(rows, "tail", "guard")], mask, inner, p, cap, "guard", audit
        )
        require(guard.commands == commands, "local rule")
    return guard._replace(probes=cost), base, adaptive


def records(rows, h, audit_all=False, *, tag="tail", rules=RULES, reader=trial):
    for law, p in enumerate(LAWS):
        count, text = take(rows, tag, "pilot", h, law)
        errors = int(count)
        require(len(text) == 37 and not set(text) - set("012345678"), "calibration")
        falls = tuple(map(int, text))
        require(law or not errors, "deterministic disagreement")
        require(sum(min(n, 8 - n) for n in falls) <= errors, "inconsistent falls")
        menus, choices = {}, {}
        for j, name in enumerate(MENUS):
            kind, index, *fields = take(rows, tag)
            require(int(index) == j, "menu order")
            if kind == "same":
                (other,) = map(int, fields)
                require(0 <= other < j, "library alias")
                menus[name] = menus[MENUS[other]]
                for cap in CAPS:
                    for i in range(TRIALS):
                        for rule in rules:
                            choices[name, i, cap, rule] = choices[
                                MENUS[other], i, cap, rule
                            ]
                continue
            require(kind == "menu", "menu tag")
            bits, inner = fields
            menu = int(bits), inner
            check_menu(*menu)
            require(j or menu == (0, "-" * 37), "primitive menu")
            for i in range(TRIALS):
                for cap in CAPS:
                    audit = audit_all or (i == 0 and (h + law + j) % 32 == 0)
                    result = reader(rows, menu, p, i, cap, errors, falls, audit)
                    for rule, choice in zip(rules, result, strict=True):
                        choices[name, i, cap, rule] = choice
                        for peer, existing in menus.items():
                            if existing == menu:
                                require(
                                    choice == choices[peer, i, cap, rule], "menu drift"
                                )
            menus[name] = menu
        yield law, menus, choices


def panels(audit_all, *, directory=HERE, ids=PANELS, **format_options):
    for panel in ids:
        with lzma.open(directory / f"panel-{panel}.csv.xz", "rt") as raw:
            rows = csv.reader(raw)
            for h in range(panel, panel + 96):
                for group in records(rows, h, audit_all, **format_options):
                    yield str(panel), h, *group
            require(next(rows, None) is None, "extra records")


def scopes(panel, law, cap, name):
    yield "all", "all", "both", "all"
    yield panel, "all", "both", "all"
    yield "all", "all", str(cap), "all"
    yield "all", str(law), str(cap), "all"
    yield "all", "all", "both", name
    if law == 1 and cap == 96:
        yield panel, "1", "96", "all"
        yield "all", "1", "96", name


class Tails:
    def __init__(self):
        self.paired = Comparison(TRIALS)
        self.reset = [0] * 3
        self.worst = [float("inf")] * 6
        self.severe = [0, 0]
        self.clusters = [set(), set()]

    def add(self, h, total, reference, left, right):
        pairs = list(zip(left, right, strict=True))
        same = sum(x.commands == y.commands for x, y in pairs) / TRIALS
        counts = outcomes([x.scores[0] - y.scores[0] for x, y in pairs])
        self.paired.add(h, (), same, total, reference, counts)
        reset = outcomes([x.scores[3] - y.scores[3] for x, y in pairs])
        for k, n in enumerate(reset):
            self.reset[k] += n
        for offset, pair in enumerate(pairs):
            for k, row in enumerate(pair):
                if row.scores[3] < -1000:
                    self.severe[k] += 1
                    self.clusters[k].add((h, offset))
            for start in (0, 3):
                a, b = (x.scores[start] for x in pair)
                for k, v in enumerate((a, b, a - b), start):
                    self.worst[k] = min(self.worst[k], v)

    def summary(self):
        return (
            *self.paired.summary(),
            *self.reset,
            *self.worst,
            *self.severe,
            *map(len, self.clusters),
        )


def compare(data, *, rules=RULES, groups_for=scopes, stats=Tails):
    groups = defaultdict(stats)
    first = rules[0]
    for panel, h, law, menus, choices in data:
        for name, (mask, _) in menus.items():
            for cap in CAPS:
                sums = {r: totals(choices, mask, name, cap, r, TRIALS) for r in rules}
                rows = {
                    r: [choices[name, i, cap, r] for i in range(TRIALS)] for r in rules
                }
                for ref in rules[1:]:
                    for key in groups_for(panel, law, cap, name):
                        groups[*key, ref].add(
                            h, sums[first], sums[ref], rows[first], rows[ref]
                        )
    return groups


def report(groups, extra=()):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    header = [
        "panel",
        "law",
        "cap",
        "menu",
        "vs",
        "histories",
        "pairs",
        "wins",
        "ties",
        "losses",
        "history_wins",
        "history_ties",
        "history_losses",
        "same_policy",
    ]
    fields = (*SCORES, *COSTS)
    header.extend([*fields, *("ref_" + f for f in fields)])
    for f in SCORES:
        header.extend(("delta_" + f, "se_" + f))
    header.extend(
        [
            "reset_wins",
            "reset_ties",
            "reset_losses",
            "min_return",
            "min_ref_return",
            "worst_loss",
            "min_reset",
            "min_ref_reset",
            "worst_reset_loss",
            "severe",
            "ref_severe",
            "clusters",
            "ref_clusters",
        ]
    )
    header.extend(extra)
    out.writerow(header)
    for key, stats in sorted(groups.items()):
        row = [
            *key,
            *(f"{x:.9f}" if isinstance(x, float) else x for x in stats.summary()),
        ]
        require(len(row) == len(header), "column count")
        out.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="check all scores by forward propagation"
    )
    with (HERE / "replay.csv").open() as file:
        replay(csv.reader(file))
    report(compare(panels(parser.parse_args().all)))
