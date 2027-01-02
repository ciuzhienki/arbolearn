"""Replay the common decision panel with independent keys and paired timing checks."""

import json
import math
import sys
from functools import cache
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "divisor"
sys.path.insert(0, str(SHARED))
try:
    import decode
    import design
    import report
    import review
finally:
    sys.path.pop(0)


def identity(u):
    if u.task == "G":
        return decode.panels._opening(u.seed)
    if u.task == "D":
        return decode.boxes.key(u.seed)
    return tuple(sorted(decode.schedule.world(u.seed)))


@cache
def previous():
    units = {task: set() for task in design.TASKS}
    occupied = set()
    salts = json.loads((SHARED / "reveals.json").read_bytes())
    commitments = json.loads((SHARED / "commitments.json").read_bytes())
    for stage in ("selection", "screen"):
        salt = bytes.fromhex(salts[stage])
        design.require(design.sha(salt) == commitments[stage], "earlier draw")
        for batch in design.schedule(salt, design.SIZES[stage], occupied):
            for unit in batch:
                units[unit.task].add(identity(unit))
    return units


def clocks(group, method):
    pairs = [
        (u.plays[*case, method].ns, u.plays[*case, "T16"].ns)
        for u in group
        for case in design.CASES
    ]
    short = [(a, b) for a, b in pairs if max(a, b) <= 5_000_000]

    def totals(data):
        return sum(a for a, _ in data), sum(b for _, b in data)

    x, y = totals(pairs)
    a, b = totals(short)
    return (
        method,
        len(pairs),
        x / y,
        median(i / j for i, j in pairs),
        len(pairs) - len(short),
        x - y - a + b,
        a / b if b else "-",
    )


def secondary(parts):
    overall = report.combine(parts)
    # Exclude numerical equality when both quantities reduce to the same mean.
    wins = sum(
        v.gain > v.se and not math.isclose(v.gain, v.se, rel_tol=1e-12) for v in parts
    )
    gain = wins >= 2 and min(v.gain for v in parts) >= -0.10
    risk = (
        overall.excess <= 0.005
        and max(v.excess for v in parts) <= 0.01
        and max(v.harm for v in parts) <= 0.05
    )
    return overall.gain, overall.se, wins, int(gain), int(risk)


class Report(report.Report):
    def __init__(self):
        super().__init__()
        self.tables.update(
            clocks=report.sheet(
                "stage task method pairs ratio median_pair_ratio over_5ms excess_ns_in_slow_pairs other_ratio"
            ),
            overlap=report.sheet("stage task units reused"),
            multiple=report.sheet("stage gain se above_se effect_check risk_check"),
        )

    def inspect(self, stage, groups):
        super().inspect(stage, groups)
        for t, g in groups.items():
            shared = previous()[t]
            duplicates = sum(identity(row.unit) in shared for row in g)
            self.tables["overlap"].append((stage, t, len(g), duplicates))
            for m in ("W16", "M16"):
                self.tables["clocks"].append((stage, t, *clocks(g, m)))
        if stage != "selection":
            parts = [
                report.paired(g, "M16", "T16", 0, self.choices[t][1])[0]
                for t, g in groups.items()
            ]
            self.tables["multiple"].append((stage, *secondary(parts)))


def configure():
    """Bind only this process to the new source lock, commitments, and tables."""
    design.HERE = review.HERE = HERE
    review.Report = Report


if __name__ == "__main__":
    configure()
    review.main()
