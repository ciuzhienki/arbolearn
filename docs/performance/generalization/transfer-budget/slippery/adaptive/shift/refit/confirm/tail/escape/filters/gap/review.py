"""Count distinct calibrations and score the frozen rules on intermediate laws."""

import argparse
import csv
import lzma
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from tail.escape.filters import review as filters
from tail.escape.filters.gap.sample import LAWS, PANELS

base = filters.base
EXTRA = (
    *filters.EXTRA,
    "calibrations",
    "enabled",
    "enable_rate",
    "min_errors",
    "max_errors",
    "mean_errors",
    "changed_vs_guard",
    "stay",
    "ref_stay",
)


def pilot(rows, h, law):
    # Index zero is stochastic on this grid.
    count, text = base.take(rows, "escape", "pilot", h, law)
    errors = int(count)
    base.require(len(text) == 37 and not set(text) - set("012345678"), "calibration")
    falls = tuple(map(int, text))
    base.require(
        sum(min(n, 8 - n) for n in falls) <= errors <= 1184, "inconsistent falls"
    )
    return errors, falls


def records(rows, h, audit_all):
    for law, p in enumerate(LAWS):
        errors, falls = pilot(rows, h, law)
        libraries = []
        for j, name in enumerate(base.MENUS):
            kind, index, *fields = base.take(rows, "escape")
            base.require(int(index) == j, "menu order")
            if kind == "same":
                (other,) = map(int, fields)
                base.require(0 <= other < j, "library alias")
                menu, cells = libraries[other]
            else:
                base.require(kind == "menu", "menu tag")
                mask, inner = fields
                menu = int(mask), inner
                base.check_menu(*menu)
                base.require(j or menu == (0, "-" * 37), "primitive menu")
                cells = {k: [] for k in base.CAPS}
                for i in range(base.TRIALS):
                    audit = audit_all or (i == 0 and (h + law + j) % 32 == 0)
                    for cap in base.CAPS:
                        cells[cap].append(
                            filters.trial(rows, menu, p, i, cap, errors, falls, audit)
                        )
                for other_menu, other_cells in libraries:
                    if menu == other_menu:
                        base.require(cells == other_cells, "menu drift")
            libraries.append((menu, cells))
            for cap, batch in cells.items():
                methods = dict(
                    zip(filters.RULES, zip(*batch, strict=True), strict=True)
                )
                yield p, errors, name, menu, cap, methods


def panels(audit_all):
    for first in PANELS:
        with lzma.open(HERE / f"panel-{first}.csv.xz", "rt") as raw:
            rows = csv.reader(raw)
            for h in range(first, first + 96):
                for group in records(rows, h, audit_all):
                    yield str(first), h, *group
            base.require(next(rows, None) is None, "extra rows")


class Stats(filters.FilterStats):
    def __init__(self):
        super().__init__()
        self.counts = {}
        self.changed = 0
        self.stay = self.ref_stay = 0.0

    def calibration(self, h, p, errors):
        base.require(
            self.counts.setdefault((h, p), errors) == errors, "calibration drift"
        )

    def summary(self):
        errors = self.counts.values()
        n = len(errors)
        enabled = sum(map(filters.sufficient_variation, errors))
        pairs = sum(self.paired.pairs)
        return (
            *super().summary(),
            n,
            enabled,
            enabled / n,
            min(errors),
            max(errors),
            sum(errors) / n,
            self.changed,
            self.stay / pairs,
            self.ref_stay / pairs,
        )


def scopes(panel, p, cap, name):
    for cohort in ("all", panel):
        yield cohort, f"{p:.2f}", str(cap), "all"
        yield cohort, f"{p:.2f}", "both", "all"
        yield cohort, "all", "both", "all"
    yield "all", "all", str(cap), "all"
    yield "all", "all", "both", name


def retention(p, inner, command):
    # If every step stays at reset, restarting the same skill repeats its first primitive.
    return filters.stay(p, inner[36] if command == "4" else command)


def compare(audit_all=False):
    groups = defaultdict(Stats)
    for panel, h, p, errors, name, (mask, inner), cap, rows in panels(audit_all):
        choices = {
            (name, i, cap, r): row
            for r, seq in rows.items()
            for i, row in enumerate(seq)
        }
        totals = {
            r: base.totals(choices, mask, name, cap, r, base.TRIALS) for r in rows
        }
        stays = {
            r: sum(retention(p, inner, x.commands[36]) for x in seq)
            for r, seq in rows.items()
        }
        keys = tuple(scopes(panel, p, cap, name))
        for rule in filters.RULES[:3]:
            left = rows[rule]
            costs = filters.tradeoffs(p, left, rows["escape"], rows["guard"])
            changed = sum(
                a.commands != b.commands
                for a, b in zip(left, rows["guard"], strict=True)
            )
            for peer in ("guard", "escape"):
                if peer == rule:
                    continue
                right = rows[peer]
                paired = list(zip(left, right, strict=True))
                recovered = sum(y.scores[3] < -1000 <= x.scores[3] for x, y in paired)
                introduced = sum(x.scores[3] < -1000 <= y.scores[3] for x, y in paired)
                extra = recovered, introduced, *costs
                batch = base.Tails()
                batch.add(h, totals[rule], totals[peer], left, right)
                for key in keys:
                    stats = groups[*key, f"{rule}/{peer}"]
                    stats.update(h, totals[rule], totals[peer], batch, extra)
                    stats.calibration(h, p, errors)
                    stats.changed += changed
                    stats.stay += stays[rule]
                    stats.ref_stay += stays[peer]
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="audit all scores by forward propagation"
    )
    base.report(compare(parser.parse_args().all), EXTRA)
