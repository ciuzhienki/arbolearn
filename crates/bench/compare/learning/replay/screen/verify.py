"""Check validation panels, rebuild stopping schedules, and export all cases."""

import argparse
import csv
from pathlib import Path

import screen
import traces
import witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="scratch output directory")
    parser.add_argument(
        "--logs", type=Path, help="optional directory with pilot.log, c.log, d.log"
    )
    parser.add_argument(
        "--check",
        type=Path,
        help="optional output of the Rust return_bounds example for records-single.csv",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.logs:
        raw = args.out / "evidence.jsonl"
        raw.write_text("".join(traces.collect(args.logs)))
    else:
        raw = traces.ARCHIVE / "screen/evidence.jsonl"
    data = {mode: [] for mode in traces.MODES}
    differences = []
    witnesses = []
    costs = []
    for r, prior in traces.records(raw):
        for mode, trial in zip(traces.MODES, traces.flatten(r), strict=True):
            evidence = list(traces.rows(r, trial, prior if mode == "wide" else None))
            data[mode].extend(evidence)
            group = [dict(zip(traces.HEADER, row, strict=True)) for row in evidence]
            costs.append(
                {
                    "panel": r["panel"],
                    "task": r["task"],
                    "seed": r["seed"],
                    "mode": mode,
                    "pick": trial["pick"],
                    "mean_direct": trial["means"][0],
                    "mean_search": trial["means"][1],
                    "roots": sum(e["steps"] for e in trial["direct"]),
                    **screen.costs(group),
                }
            )
        changes = list(witness.changes(r))
        differences += changes
        witnesses.extend(witness.probes(r, changes))
    screen.save(args.out / "evaluations.csv", costs)
    print("action changes", len(differences), "probed", len(witnesses))
    for name, result in [("changes", differences), ("probes", witnesses)]:
        path = args.out / (name + ".csv")
        if result:
            screen.save(path, result)
        else:
            path.write_text("")
    for mode in traces.MODES:
        trials = [t for t in costs if t["mode"] == mode]
        print(
            mode,
            len(trials),
            "evaluations,",
            sum(t["pick"] for t in trials),
            "select Search",
            *(f"{k} {sum(t[k] for t in trials)}" for k in (*screen.COSTS, "roots")),
        )
        if mode.startswith("explicit"):
            continue
        path = args.out / ("records.csv" if mode == "wide" else "records-single.csv")
        with path.open("w", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(traces.HEADER)
            writer.writerows(data[mode])
        choices = screen.study(screen.read(path))
        summary = list(screen.summarize(choices))
        screen.save(path.with_suffix(".choices.csv"), choices)
        screen.save(path.with_suffix(".summary.csv"), summary)
        if mode == "single":
            for row in summary:
                if row["panel"] == "pooled":
                    print(
                        row["task"],
                        row["scope"],
                        row["rule"],
                        "saved",
                        *(
                            f"{k} {row['saved_' + k]}/{row['full_' + k]} ({row['percent_' + k]:.2f}%)"
                            for k in screen.COSTS
                        ),
                    )
            if args.check:
                compare(args.check, choices)


def compare(path, choices):
    with path.open() as fp:
        rows = csv.DictReader(fp)
        assert rows.fieldnames == list(choices[0])[:14]
        for rust, python in zip(rows, choices, strict=True):
            for k, value in rust.items():
                assert type(python[k])(value) == python[k], (k, rust, python)
    print("Rust matched all", len(choices), "certificates")


if __name__ == "__main__":
    main()
