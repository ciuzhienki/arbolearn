# usage: python3 -BS hazards.py --states FILE
"""Separate the skill corridor from states where one primitive can cause a fall."""

import argparse
import csv
from pathlib import Path

BANDS = ("intermediate", "noisy", "rare", "delayed")
FIELDS = ("direct", "inside", "later", "tail")


def read(path):
    with path.open() as src:
        yield from csv.DictReader(src, delimiter="\t")


def total(rows, field):
    return sum(int(row[field]) for row in rows)


def counts(rows):
    samples = sum(total(rows, k) for k in FIELDS[:3])
    falls = sum(total(rows, k + "_falls") for k in FIELDS[:3])
    return samples, falls


def summarize(path):
    groups = {}
    for row in read(path):
        b, s = int(row["band"]), int(row["state"])
        if b not in range(4) or int(row["draws"]) != 768:
            raise ValueError("unknown band or missing draws")
        group = groups.setdefault((BANDS[b], row["cap"], row["mode"]), {})
        if s in group:
            raise ValueError("duplicate state")
        group[s] = row

    result = []
    for archived in read(Path(__file__).with_name("coverage.tsv")):
        key = archived["band"], archived["cap"], archived["mode"]
        cliff = key[0] in BANDS[:2]
        end = 37 if cliff else 18
        corridor = range(24, 35) if cliff else range(15, 18)
        exposed = (*range(25, 35), 36) if cliff else (15, 16, 17)
        block = groups[key]
        if set(block) != set(range(end)):
            raise ValueError("incomplete state grid")
        all_states = archived["subset"] == "all"
        rows = [block[s] for s in (range(end) if all_states else corridor)]
        for field in FIELDS:
            for column in (field, field + "_falls"):
                if total(rows, column) != int(archived[column]):
                    raise ValueError(f"state coverage mismatch at {key} for {column}")
        if all_states:
            risk = [block[s] for s in exposed]
            rest = [block[s] for s in block if s not in exposed]
            if counts(rest)[1] or total(rest, "tail_falls"):
                raise ValueError("fall outside a state with immediate exposure")
            reset = [block[36]] if cliff else []
            result.append(
                (
                    *key,
                    len(exposed),
                    *counts(risk),
                    total(risk, "tail"),
                    total(risk, "tail_falls"),
                    *(counts(reset) if cliff else ("NA", "NA")),
                )
            )
    if len(groups) != 48 or len(result) != len(groups):
        raise ValueError("expected two caps and six allocations for each band")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True, type=Path)
    rows = summarize(parser.parse_args().states)
    print(
        "band\tcap\tmode\tstates\tused\tfalls\ttail\ttail_falls\treset_used\treset_falls"
    )
    for row in rows:
        print(*row, sep="\t")
