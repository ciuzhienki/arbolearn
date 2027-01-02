"""Check the spending decision and compare all fits, including empty libraries."""

import argparse
import csv
import lzma
import sys
from collections import defaultdict
from pathlib import Path

from gather import HISTORIES

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired import Comparison, outcomes, report, totals
from policies import CAPS, check_menu, decode, require

TRIALS = 12
LAWS = (1.0, 0.99, 0.97, 0.95, 0.90, 0.70, 1 / 3)
MENUS = ("none", "positive", "complete")
RULES = ("full", "any", "whole", "adaptive")
EXTRA = ("complete_fit", "positive_fit", "disagreements", "uses_probes")


def take(rows, *tags):
    prefix = ["refit", *map(str, tags)]
    row = next(rows, None)
    require(row and row[: len(prefix)] == prefix, f"expected {prefix}")
    return row[len(prefix) :]


def records(rows, h, audit_all=False):
    visits, episodes, wins, initial, recurrent, all_starts, pos_starts = map(
        int, take(rows, "source", h)
    )
    require(visits == (2 if h % 2 else 8) and episodes == 8, "source")
    require(
        0 <= wins <= 8 and 8 <= initial <= 512 and 0 < recurrent <= initial * visits,
        "inference",
    )
    require(0 <= all_starts <= 11 and 0 <= pos_starts <= 11, "source menu")
    require(wins >= 2 or not (all_starts or pos_starts), "insufficient successes")
    for law, p in enumerate(LAWS):
        missing, separate = map(int, take(rows, "pilot", h, law))
        require(0 <= missing <= 1184 and separate == int(missing > 37), "gate")
        if law == 0:
            require(not missing, "deterministic disagreement")
        menus, choices = {}, {}
        for j, name in enumerate(MENUS):
            kind, menu, *fields = take(rows)
            require(int(menu) == j, "menu order")
            if kind == "same":
                (previous,) = map(int, fields)
                require(0 <= previous < j, "invalid library alias")
                other = MENUS[previous]
                menus[name] = menus[other]
                for i in range(TRIALS):
                    for cap in CAPS:
                        for rule in RULES:
                            choices[name, i, cap, rule] = choices[other, i, cap, rule]
            else:
                require(kind == "menu", "menu tag")
                bits, inner = fields
                mask = int(bits)
                check_menu(mask, inner)
                menus[name] = mask, inner
                for i in range(TRIALS):
                    for cap in CAPS:
                        for k, rule in enumerate(RULES):
                            row = take(rows, "row", i, cap, k)
                            audit = audit_all or (i == 0 and (h + law + j) % 4 == k)
                            choice = decode(row, mask, inner, p, cap, rule, audit)
                            choices[name, i, cap, rule] = choice
                            for peer in MENUS[:j]:
                                if menus[name] == menus[peer]:
                                    require(
                                        choice == choices[peer, i, cap, rule],
                                        "same menu diverged",
                                    )
            if not (0, pos_starts, all_starts)[j]:
                require(menus[name] == (0, "-" * 37), "spurious skill")
        source = (
            wins,
            initial,
            recurrent,
            int(all_starts > 0),
            int(pos_starts > 0),
            missing,
            separate,
        )
        yield h, law, menus, choices, source


def read(audit_all=False):
    with lzma.open(HERE / "outcomes.csv.xz", "rt") as archive:
        rows = csv.reader(archive)
        for h in HISTORIES:
            yield from records(rows, h, audit_all)
        require(next(rows, None) is None, "extra records")


def contrasts(gate):
    for menu in MENUS:
        for rule in RULES:
            yield menu, menu, rule, menu, rule
            yield menu, menu, rule, "all", rule
    for a, b in (("complete", "none"), ("positive", "none"), ("complete", "positive")):
        yield a, b, gate, a, b


def collect(data):
    result = defaultdict(lambda: Comparison(TRIALS))
    for h, law, menus, choices, source in data:
        regime = "third" if h % 2 else "0.15"
        gate = "adaptive" if source[-1] else "whole"
        for cap in CAPS:
            sums = {
                (name, rule): totals(choices, menus[name][0], name, cap, rule, TRIALS)
                for name in MENUS
                for rule in RULES
            }
            for name, peer, reference, group, label in contrasts(gate):
                wtl = outcomes(
                    [
                        choices[name, i, cap, gate].scores[0]
                        - choices[peer, i, cap, reference].scores[0]
                        for i in range(TRIALS)
                    ]
                )
                for population, scenario, budget in [
                    ("all", str(law), str(cap)),
                    ("all", str(law), "both"),
                    ("all", "all", str(cap)),
                    ("all", "all", "both"),
                    (regime, "all", "both"),
                    (regime, str(law), "both"),
                ]:
                    result[population, scenario, budget, group, label].add(
                        h,
                        source,
                        int(menus[name] == menus[peer]),
                        sums[name, gate],
                        sums[peer, reference],
                        wtl,
                    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="check every recorded score by forward propagation",
    )
    report(collect(read(parser.parse_args().all)), "gate_menu", EXTRA)
