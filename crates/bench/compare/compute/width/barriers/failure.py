"""Account for the failed selection without producing a choice or testing the alternatives."""

import argparse
import json
from pathlib import Path

import audit
import decode
from audit import HERE, design, report, review


def jobs():
    released = json.loads((HERE / "reveals.json").read_bytes())
    design.require(set(released) == {"selection"}, "only selection is open")
    key = design.checked("selection", released["selection"])
    return design.schedule(key, design.SIZES["selection"], set())


def checks(batches, records, fresh):
    names = {f"selection-{i}.tsv.gz" for i in range(len(batches))}
    raw = review.inventory(records, names)
    if not fresh:
        design.require(
            raw == (HERE / "records.sha256").read_bytes(), "original record digests"
        )
    groups, hashes = decode.read("selection", batches, records, set())
    design.require(
        (HERE / "decisions.sha256").read_bytes() == review.checksums(hashes),
        "different non-clock fields",
    )
    try:
        list(audit.allocations(groups))
    except ValueError as error:
        design.require(str(error) == "coverage, cost or peak", "unexpected failure")
    else:
        raise ValueError("expected rejection")
    failures = report.sheet(
        "task index prior rich budget method visits observed_peak planned_peak"
    )
    costs = report.sheet("task actions direct early visits rows moves ns")
    for task, g in groups.items():
        n = direct = early = visits = rows = moves = elapsed = 0
        for unit in g:
            for (prior, rich, b, m), x in unit.plays.items():
                n += 1
                direct += m == "Z"
                visits += x.visits
                rows += x.rows
                moves += x.moves
                elapsed += x.ns
                if m == "Z" or x.visits == b:
                    continue
                early += 1
                design.require(task in "GD" and x.visits < b, "unexpected stop")
                peak = (
                    audit.counts(x.admitted.bit_count(), b, m[0])[0]
                    if m[0] in "WM"
                    else "-"
                )
                failures.append(
                    (task, unit.unit.index, prior, rich, b, m, x.visits, x.peak, peak)
                )
        costs.append((task, n, direct, early, visits, rows, moves, elapsed))
    return report.table(failures), report.table(costs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--worker", type=Path)
    args = cli.parse_args()
    audit.configure()
    review.verify_sources()
    batches = jobs()
    if args.worker:
        args.records.mkdir()
        review.collect(args.worker.resolve(), {"selection": batches}, args.records, 4)
    failures, costs = checks(batches, args.records, args.worker is not None)
    design.require(failures == (HERE / "stops.tsv").read_text(), "stop table")
    if args.worker:
        print(costs, end="")
    else:
        design.require(costs == (HERE / "costs.tsv").read_text(), "cost table")
    print("Reproduced the rejection at selection. No control was selected.")


if __name__ == "__main__":
    main()
