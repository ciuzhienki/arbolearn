"""Reconstruct the pre-search choice and pair results by training history."""

import argparse
import csv
import lzma
import sys
from collections import defaultdict
from pathlib import Path

from spending import use_probes

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]

from paired import Comparison, outcomes, report, totals
from policies import require
from review import CAPS, MENUS, RULES, TRIALS, records

PANELS = (400, 600)
EXTRA = ("pilot_disagreements", "previous_probes", "revised_probes")


def data(audit_all):
    for panel in PANELS:
        for first in (panel, panel + 48):
            with lzma.open(HERE / f"panel-{first}.csv.xz", "rt") as archive:
                rows = csv.reader(archive)
                for h in range(first, first + 48):
                    for group in records(rows, h, audit_all):
                        yield panel, *group
                require(next(rows, None) is None, "extra records")


def compare(results):
    groups = defaultdict(lambda: Comparison(TRIALS))
    for panel, h, law, menus, choices, source in results:
        errors, orig = source[-2:]
        previous = "adaptive" if orig else "whole"
        for cap in CAPS:
            revised = use_probes(errors, cap)
            current = "adaptive" if revised else "whole"
            info = (*source[:3], errors, orig, int(revised))
            for menu in MENUS:
                sums = {
                    key: totals(choices, menus[menu][0], menu, cap, key, TRIALS)
                    for key in RULES
                }
                for label in (*RULES, "original"):
                    peer = previous if label == "original" else label
                    pairs = outcomes(
                        [
                            choices[menu, i, cap, current].scores[0]
                            - choices[menu, i, cap, peer].scores[0]
                            for i in range(TRIALS)
                        ]
                    )
                    for cohort, scenario, limit, role in [
                        ("all", "all", "both", "all"),
                        (str(panel), "all", "both", "all"),
                        (str(panel), "all", str(cap), "all"),
                        ("all", "all", str(cap), "all"),
                        ("all", str(law), str(cap), "all"),
                        ("all", str(law), "both", "all"),
                        ("all", "all", "both", menu),
                    ]:
                        groups[cohort, scenario, limit, role, label].add(
                            h,
                            info,
                            int(current == peer),
                            sums[current],
                            sums[peer],
                            pairs,
                        )
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="verify every score by forward propagation"
    )
    report(
        compare(data(parser.parse_args().all)),
        "revised_menu",
        EXTRA,
        cohort="panel",
        same="same_rule",
    )
