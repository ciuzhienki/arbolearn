# usage: replay.py (--records DIR | --fresh DIR)
"""Describe a separate clock replay after matching all deterministic decisions."""

import argparse
import csv
import gzip
import hashlib
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import observe as r
import report as a
import review


def record_panel(path, jobs, expected, pools):
    # Match the complete observation and action signature checked independently on Arm.
    signature = hashlib.sha256()
    with gzip.open(path, "rt", encoding="ascii") as data:
        tag, time, *table_values = next(data).split()
        r.require(
            tag == "T"
            and int(time) > 0
            and list(map(int, table_values))
            == [r.risks()[k] for k in sorted(r.risks())],
            "risk table",
        )
        table = (int(time),)
        for key in jobs:
            panel, index, _ = key
            row = next(data).split()
            r.require(
                row[:-1] == ["P", *map(str, key)] and int(row[-1]) > 0, "replay key"
            )
            signature.update(("\t".join(row[:-1]) + "\n").encode())
            blind = panel in r.BLIND
            for _ in range(8 * (len(r.VIEWS) if blind else 1)):
                signature.update(next(data).encode())
            for cell, order in r.order(index, blind):
                arms = {}
                for name in order:
                    fields = next(data).split()
                    r.require(
                        fields[:4] == ["D", *map(str, cell), name], "replay order"
                    )
                    signature.update(
                        ("\t".join(fields[:5] + fields[11:]) + "\n").encode()
                    )
                    t = tuple(map(int, fields[5:11]))
                    r.require(
                        min(t) >= 0 and t[0] > 0 and t[0] == sum(t[1:]),
                        "replay stage times",
                    )
                    arms[name] = SimpleNamespace(times=t)
                if blind:
                    pools[cell].append(
                        SimpleNamespace(panel=panel, arms=arms, table_ns=table)
                    )
        r.require(
            next(data, None) is None and signature.hexdigest() == expected,
            "replay signature",
        )


def clocks(path, archived):
    review.validate_sources()
    review.check_selection()
    salts = r.check_seeds(r.HERE / "seeds.json")
    names = review.filenames(path, r.COUNTS)
    if archived:
        r.require(
            review.inventory(path, names) == (r.HERE / "replay.sha256").read_text(),
            "replay fingerprint",
        )
    with (r.HERE / "decisions.tsv").open() as file:
        expected = {
            row["panel"]: row["sha256"] for row in csv.DictReader(file, delimiter="\t")
        }
    pools = {k: [] for k in r.CELLS}
    for panel in r.COUNTS:
        record_panel(
            path / (panel + ".tsv.gz"), r.jobs(salts, panel), expected[panel], pools
        )
    rows = []
    for cell, group in pools.items():
        for name in r.METHODS:
            values = sorted(a.previous.elapsed(p, name) for p in group)

            def quantile(q, values=values):
                return values[math.ceil(q * len(values)) - 1]

            limits = ["-"] * 6
            if name in ("w2", "w4"):
                first, second, estimate, _, lower, passed = a.timing(
                    group, name, 1.02, 4
                )[4:]
                limits = [
                    first,
                    second,
                    estimate,
                    lower,
                    passed,
                    int(passed != a.timing(group, name, 1.02, 16)[-1]),
                ]
            rows.append(
                [
                    *cell,
                    name,
                    len(values),
                    statistics.fmean(values),
                    statistics.median(values),
                    quantile(0.95),
                    quantile(0.99),
                    max(values),
                    *limits,
                ]
            )
    return a.previous.render(
        "view B method pools mean_us median_us p95_us p99_us max_us margin_a_us margin_b_us margin_us lower_us pass unstable",
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    result = clocks(args.records or args.fresh, args.records is not None)
    if args.records:
        r.require(
            (r.HERE / "replay.tsv").read_bytes() == result.encode("ascii"),
            "replay clock report",
        )
    print(result, end="")
