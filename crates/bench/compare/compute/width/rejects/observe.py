"""Apply the frozen phase comparison to the proof-aware game adapters."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
EARLIER = HERE.parent / "barriers"
sys.path.insert(0, str(EARLIER))
try:
    import audit
    import decode
    from audit import design, report, review
finally:
    sys.path.pop(0)


def board(seed):
    path = decode.panels._opening(seed)
    solver = decode.panels._oracle()
    solver.stdin.write(f"{seed}\t{path}\n")
    solver.stdin.flush()
    key, own, opponent, size, _ = solver.stdout.readline().rstrip("\n").split("\t")
    design.require(
        key == str(seed) and int(size) == len(path.split(",")), "prior opening"
    )
    return own, opponent


def excluded():
    release = json.loads((EARLIER / "reveals.json").read_bytes())
    commits = json.loads((EARLIER / "commitments.json").read_bytes())
    salt = bytes.fromhex(release["selection"])
    design.require(design.sha(salt) == commits["selection"], "earlier selection")
    keys = set()
    n = design.SIZES["selection"]
    for shard in design.schedule(salt, n, set()):
        for unit in shard:
            if unit.task == "G":
                identity = board(unit.seed)
            elif unit.task == "D":
                identity = decode.boxes.key(unit.seed)
            else:
                identity = tuple(sorted(decode.schedule.world(unit.seed)))
            keys.add((unit.task, identity))
    design.require(len(keys) == n * len(design.TASKS), "earlier identifiers")
    return keys


def read(stage, shards, folder, seen):
    if stage == "selection":
        design.require(not seen, "selection first")
        seen.update(excluded())
    return decode.read(stage, shards, folder, seen)


def visit_tables(groups):
    profiles, early, samples, saved = (Counter() for _ in range(4))
    for task, group in groups.items():
        for u in group:
            for (p, r, b, m), x in u.plays.items():
                if m == "Z":
                    continue
                condition = task, m, b
                short = x.visits < b
                samples[condition] += 1
                if short:
                    design.require(
                        task in "GD" and u.labels[x.action] == max(u.labels.values()),
                        "unverified early proof",
                    )
                    early[condition] += 1
                    saved[condition] += b - x.visits
                if m[0] not in "WM":
                    continue
                k = min(len(u.labels), int(m[1:]))
                counts = audit.counts(k, b, m[0])
                design.require(
                    x.admitted == u.plays[p, r, b, "T" + m[1:]].admitted,
                    "changed admission",
                )
                covered = x.tried & x.admitted == x.admitted
                extra = bool(x.tried & ~x.admitted)
                if task == "J":
                    design.require(
                        x.peak == counts[0] and covered and not extra,
                        "scheduling allocation",
                    )
                profiles[
                    task, m, k, b, counts, int(short), x.peak, int(covered), int(extra)
                ] += 1
    stops = [(*key, n, early[key], saved[key]) for key, n in sorted(samples.items())]
    rows = [
        (
            task,
            m,
            k,
            b,
            ",".join(map(str, counts)),
            counts[0],
            ended,
            peak,
            complete,
            extra,
            n,
        )
        for (task, m, k, b, counts, ended, peak, complete, extra), n in sorted(
            profiles.items()
        )
    ]
    return stops, rows


class Report(audit.Report):
    def __init__(self):
        super().__init__()
        self.tables.update(
            stops=report.sheet("stage task method budget decisions early saved"),
            schedule=report.sheet(
                "stage task method candidates budget planned_counts planned_peak early peak covered outside decisions"
            ),
        )

    def inspect(self, stage, groups):
        stops, profiles = visit_tables(groups)
        self.tables["stops"].extend((stage, *row) for row in stops)
        self.tables["schedule"].extend((stage, *row) for row in profiles)
        report.Report.inspect(self, stage, groups)
        for t, group in groups.items():
            for m in ("W16", "M16"):
                self.tables["clocks"].append((stage, t, *audit.clocks(group, m)))


def configure():
    design.HERE = review.HERE = HERE
    review.Report = Report
    review.decode = SimpleNamespace(read=read)


if __name__ == "__main__":
    configure()
    review.main()
