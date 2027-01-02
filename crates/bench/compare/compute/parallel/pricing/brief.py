"""Compact registered results and cross-check the decisions from raw clocks."""

import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

import plan as p
import results
import review
from plan import require


def compact(records):
    cells = defaultdict(dict)
    keys = set()
    with (records / "jobs.jsonl").open() as f:
        for line in f:
            data = json.loads(line)
            if "raw" not in data:
                continue
            key, n, w, feed, name = data["job"]
            if name == "oracle":
                continue
            keys.add(key)
            lines = data["raw"].splitlines()
            empty = int(lines[0].split()[1])
            calls = [int(t.split()[3]) for t in lines[4:11]]
            mid = sorted(calls)[3]
            known = empty > 0 and min(calls) > 0 and mid >= 20 * empty
            cells[n, w, feed, name][key] = (mid, known)
    require(len(keys) == 4, "expected a campaign")
    rows = []
    for n, w in p.SHAPES:
        for feed in p.FEEDS:
            row = {"orders": n, "width": w, "feed": feed}
            for name in p.METHODS:
                values = cells[n, w, feed, name]
                require(values.keys() == keys, "missing stream")
                row[name + "_ns"] = (
                    median(v for v, _ in values.values())
                    if all(ok for _, ok in values.values())
                    else ""
                )
            rows.append(row)
    return results.table(rows), cells


def relative(cells, n, w, feed, k, target, refs):
    span = [cells[n, w, feed, r][k] for r in refs]
    numerator, left = cells[n, w, feed, target][k]
    denominator, right = min(span, key=lambda item: item[0])
    return Fraction(numerator, denominator) if left and right else None


def check_gates(cells, table):
    gates = list(csv.DictReader(table.decode().splitlines(), delimiter="\t"))
    require(len(gates) == 4, "decision count")
    for row in gates:
        n, w = (int(row[k]) for k in ("orders", "width"))
        fusion = row["hypothesis"] == "fusion"
        label = "refresh" if fusion else "spread"
        target = "joint" if fusion else "tree"
        refs = (
            ["separate", "skip3"]
            if fusion
            else ["separate", "joint", "skip3", "skip", "update"]
        )
        threshold = Fraction(9, 10) if fusion else Fraction(4, 5)
        ratios = []
        local = []

        for key in cells[n, w, label, target]:
            value = relative(cells, n, w, label, key, target, refs)
            ratios.append(value)
            if not fusion:
                other = relative(cells, n, w, "cluster", key, target, refs)
                local.append(
                    value is not None and other is not None and 4 * other >= 5 * value
                )
        require(len(ratios) == 4, "key count")
        if None in ratios:
            outcome = "unresolved"
        elif max(ratios) <= threshold:
            outcome = "candidate"
        elif min(ratios) >= 1:
            outcome = "no_advantage"
        else:
            outcome = "unresolved"
        locality = (
            "outside_scope" if fusion else ("observed" if all(local) else "unresolved")
        )
        require(
            (row["outcome"], row["locality"]) == (outcome, locality),
            "raw gate disagreement",
        )


def costs(matrix):
    """Describe the matched quote books and actual ten-request costs."""
    cases = defaultdict(dict)
    for row in csv.DictReader(matrix.decode().splitlines(), delimiter="\t"):
        n, w = int(row["orders"]), int(row["width"])
        if (n, w) in p.PRIMARY:
            cases[n, w, row["key"]][row["feed"], row["method"]] = row
    totals = []
    for (n, w, key), case in cases.items():
        entry = {"orders": n, "width": w, "key": key}

        def steady(feed, method, case=case):
            row = case[feed, method]
            require(row["resolved"] == "1", "unresolved diagnostic")
            return int(row["median_ns"])

        def session(feed, method, case=case):
            row = case[feed, method]
            return int(row["construction_ns"]) + int(row["service_ns"])

        for method in ("update", "maxupdate"):
            methods = [k for k in p.METHODS if (k in p.MAX) == (method in p.MAX)]
            direct = min(steady("hidden", m) for m in methods)
            changed = steady("spread", method)
            entry[method + "_hidden_best_ns"] = direct
            entry[method + "_spread_ns"] = changed
            entry[method + "_saved_ns"] = direct - changed
            entry[method + "_fallback"] = int(case["spread", method]["fallback_rows"])
        all3 = [m for m in p.METHODS if m not in p.MAX]
        for feed, method in (("spread", "update"), ("raise", "tree")):
            others = [m for m in all3 if m != method]
            entry[feed + "_method"] = method
            entry[feed + "_steady_ratio"] = steady(feed, method) / min(
                steady(feed, m) for m in others
            )
            entry[feed + "_ten_ratio"] = session(feed, method) / min(
                session(feed, m) for m in others
            )
        totals.append(entry)
    require(len(totals) == 8, "primary diagnostics")
    return results.table(totals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--lock", type=Path, default=p.LOCK)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    lock = p.load(a.lock)
    require(lock["development"] is False, "campaign needed")
    checked = review.inspect(a.records, lock)
    tables = results.analyze(*checked, False)
    summary, raw = compact(a.records)
    check_gates(raw, tables["gates.tsv"])
    tables["services.tsv"] = summary
    tables["costs.tsv"] = costs(tables["matrix.tsv"])
    if a.out:
        a.out.mkdir()
    for name in ("services.tsv", "gates.tsv", "primary.tsv", "costs.tsv"):
        if a.out:
            (a.out / name).write_bytes(tables[name])
        else:
            require((p.HERE / name).read_bytes() == tables[name], name)
    print(tables["gates.tsv"].decode(), end="")


if __name__ == "__main__":
    main()
