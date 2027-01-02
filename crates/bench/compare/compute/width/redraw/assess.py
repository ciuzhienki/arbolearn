"""Compare a single redraw with visit averaging and maximization."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rejects"))
try:
    from observe import audit, decode, design, report, review
finally:
    sys.path.pop(0)


def previous():
    # The Dots and Boxes geometry has a small finite support. Recreate each earlier schedule's collision rule and keep that check across panels.
    for source in ("divisor", "prediction", "barriers", "rejects"):
        base = HERE.parent / source
        release = json.loads((base / "reveals.json").read_bytes())
        hashes = json.loads((base / "commitments.json").read_bytes())
        occupied = set()
        for stage, size in design.SIZES.items():
            if stage not in release:
                continue
            salt = bytes.fromhex(release[stage])
            design.require(design.sha(salt) == hashes[stage], "prior commitments")
            for shard in design.schedule(salt, size, occupied):
                for unit in shard:
                    yield unit.task + "-seed", unit.seed
                    if unit.task == "D":
                        yield "D", decode.boxes.key(unit.seed)


def read(stage, shards, folder, seen):
    if stage == "selection":
        design.require(not seen, "initial selection")
        seen.update(previous())
    for shard in shards:
        for unit in shard:
            key = unit.task + "-seed", unit.seed
            design.require(key not in seen, "reused instance seed")
            seen.add(key)
    return decode.read(stage, shards, folder, seen)


def early_stops(groups):
    totals, stops, savings = Counter(), Counter(), Counter()
    for task, group in groups.items():
        for unit in group:
            for (_, _, budget, method), play in unit.plays.items():
                if method == "Z":
                    continue
                key = task, method, budget
                totals[key] += 1
                if play.visits < budget:
                    design.require(
                        task != "J"
                        and unit.labels[play.action] == max(unit.labels.values()),
                        "inconsistent early decision",
                    )
                    stops[key] += 1
                    savings[key] += budget - play.visits
    return [(*key, n, stops[key], savings[key]) for key, n in sorted(totals.items())]


class Report(audit.Report):
    def __init__(self):
        super().__init__()
        del self.tables["schedule"]
        self.tables["stops"] = report.sheet(
            "stage task method budget decisions early saved"
        )

    def inspect(self, stage, groups):
        self.tables["stops"].extend((stage, *row) for row in early_stops(groups))
        report.Report.inspect(self, stage, groups)
        for task, group in groups.items():
            for m in ("W16", "M16"):
                self.tables["clocks"].append((stage, task, *audit.clocks(group, m)))


def configure():
    design.HERE = review.HERE = HERE
    review.Report = Report
    review.decode = SimpleNamespace(read=read)


if __name__ == "__main__":
    configure()
    review.main()
