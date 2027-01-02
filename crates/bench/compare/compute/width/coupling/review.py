"""Verify the archived sample or replay the same jobs with new timings."""

import argparse
import json
from pathlib import Path

from audit import verify
from estimates import bill, panels
from plan import HERE, check
from scoring import labels

ROUTES = ("savings_route", "quality_route")
OTHER_TIME = {*ROUTES, "peak_kib", "ns_per_request"}


def stable(name):
    return (
        not name.startswith("time_")
        and not name.endswith(("_ns", "_us"))
        and name not in OTHER_TIME
    )


def cell(value):
    if type(value) is bool:
        return str(int(value))
    return f"{value:.9f}" if isinstance(value, float) else str(value)


def encode(rows):
    names = list(rows[0])
    lines = ["\t".join(names)]
    for row in rows:
        check(list(row) == names, "unstable schema")
        lines.append("\t".join(cell(row[n]) for n in names))
    return "\n".join(lines) + "\n"


def projection(text):
    keys, *lines = text.splitlines()
    names = keys.split("\t")
    data = [names]
    for line in lines:
        values = line.split("\t")
        check(len(values) == len(names), "ragged table")
        data.append([v for name, v in zip(names, values, strict=True) if stable(name)])
    return data


def review(records, source, fresh, export):
    smoke, traces = {}, {}
    data = verify(records, source, fresh, smoke, traces)
    exact = labels(data)
    tables = panels(data, exact)
    times = json.loads((records / "times.json").read_bytes())["panels"]
    tables["costs"] = list(bill(data, smoke, times))
    for row in tables["costs"]:
        row["trace_sha256"] = traces[row["panel"]]
    if export:
        export.mkdir()
    else:
        check({p.stem for p in HERE.glob("*.tsv")} == set(tables), "result inventory")
    for key, rows in tables.items():
        name = key + ".tsv"
        actual = encode(rows)
        if export:
            (export / name).write_text(actual)
        if fresh or not export:
            recorded = (HERE / name).read_text()
            check(
                projection(recorded) == projection(actual)
                if fresh
                else recorded == actual,
                "changed " + name,
            )
    print(
        "Verified",
        len(smoke),
        "fixtures,",
        len(data),
        "decisions per rule,",
        sum(len(label.actions) for label in exact.values()),
        "action values",
    )
    for route in ROUTES:
        print(route, "pass" if all(row[route] for row in tables["gates"]) else "fail")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--source", type=Path, default=HERE.parents[5])
    cli.add_argument(
        "--fresh",
        action="store_true",
        help="verify the deterministic columns on a new run",
    )
    cli.add_argument("--export", type=Path, help="write the tables to a new directory")
    args = cli.parse_args()
    review(args.records, args.source, args.fresh, args.export)
