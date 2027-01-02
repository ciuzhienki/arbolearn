"""Descriptive splits after the blind analysis. Compare search with its own prior."""
# usage: python3 -BS strong.py --records DIR

import argparse
import csv
import gzip
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from report import table
from review import inventory, sources
from study import CASES, HERE, LIMITED, SEVERE, decode, plans, require


def ranks(edges):
    """Order the Dots prior from legal edges alone. Captures take priority over gifts."""
    remaining = [set(face).intersection(edges) for face in decode.boxes.FACES]

    def priority(a):
        complete = sum(s == {a} for s in remaining)
        gifts = sum(a in s and len(s) == 2 for s in remaining)
        return complete or -gifts

    return {a: priority(a) for a in edges}


def rows(path, batch):
    with gzip.open(path, "rt", encoding="ascii") as src:
        stream = csv.reader(src, delimiter="\t")
        for unit in batch:
            head = next(stream)
            require(head[:3] == ["B", unit.task, str(unit.index)], "opening")
            plays = {}
            for key in unit.jobs():
                x = next(stream)
                require(x[:5] == ["P", *map(str, key)], "measurement")
                plays[key] = tuple(map(int, [*x[5:12], x[-1]]))
            end = next(stream)
            require(end[0] == "E", "solution")
            raw = end[3].split("|")[-1].split(",")
            labels = dict(tuple(map(int, pair.split(":"))) for pair in raw)
            yield unit.task, labels, plays
        require(next(stream, None) is None, "extra data")


def collect(groups, task, labels, plays, fixed):
    best = max(labels.values())
    span = best - min(labels.values())
    optimal = sum(1 << a for a, x in labels.items() if x == best)
    order = ranks(labels) if task == "D" else {}
    direct = {}
    for p, v, b in CASES:
        z = plays[p, v, b, "Z"][0]
        require(direct.setdefault(p, z) == z, "prior changed across conditions")
        for name in dict.fromkeys(
            ("Z", "T16", "W16", "M16", "T4", "W4", "M4", fixed, *LIMITED)
        ):
            if name in LIMITED and b != 128:
                continue
            a, visits, menus, moves, admitted, tried, _peak, ns = plays[p, v, b, name]
            gain = labels[a] - labels[z]
            loss = best - labels[a]
            entry = (
                loss,
                Fraction(loss, span or 1),
                int(not loss),
                int(bool(optimal & admitted)),
                int(bool(optimal & tried)),
                int(labels[z] == best and loss > 0),
                int(gain > 0),
                int(gain < 0),
                int(gain >= SEVERE[task]),
                int(gain <= -SEVERE[task]),
                gain,
                visits,
                menus,
                0 if name == "Z" else menus,
                moves,
                ns,
            )
            groups[task, p, f"v{v}_{b}", name].append(entry)
            groups[task, p, "all", name].append(entry)
            if task == "D":
                top = max(order.values())
                kind = "capture" if top > 0 else "no_capture"
                groups[task, p, kind, name].append(entry)
                if p:
                    require(order[z] == top, "prior rank")
                    choice = (
                        "same" if a == z else "tied" if order[a] == top else "lower"
                    )
                    groups[task, p, choice, name].append(entry)
                    groups[task, p, f"{kind}_{choice}", name].append(entry)


def summarize(folder):
    schedule = dict(plans(HERE / "reveals.json"))
    require(
        inventory(folder, schedule) == (HERE / "records.sha256").read_bytes(),
        "archive mismatch",
    )
    with (HERE / "selected.tsv").open() as src:
        fixed = {
            x["task"]: x["choice"]
            for x in csv.DictReader(src, delimiter="\t")
            if x["family"] == "fixed"
        }
    groups = defaultdict(list)
    for name, batch in schedule.items():
        if name.startswith(("a-", "b-")):
            for task, labels, plays in rows(folder / f"{name}.tsv.gz", batch):
                collect(groups, task, labels, plays, fixed[task])
    header = (
        "task prior scope method count regret normalized hits admitted tried "
        "lost_to_z gains losses severe_up severe_down raw_delta visits menus model_rows moves ns"
    )
    data = [header.split()]
    for key, entries in sorted(groups.items()):
        n = len(entries)
        loss, scaled, *counts = map(sum, zip(*entries, strict=True))
        data.append((*key, n, loss / n, float(scaled / n), *counts))
    return table(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    sources()
    require(
        summarize(args.records) == (HERE / "strong.tsv").read_bytes(), "prior split"
    )
    print("Verified the separate, descriptive prior comparison.")
