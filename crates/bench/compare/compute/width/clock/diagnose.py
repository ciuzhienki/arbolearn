# usage: diagnose.py --records DIR
"""Post hoc description of the fixed controls on already verified contract records."""

import argparse
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path


def describe(path):
    expected = Path(__file__).with_name("records.sha256").read_text()
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if f"{digest}  {path.name}\n" != expected:
        raise ValueError("expected the original clock archive")
    menus = changed = same_ns = 0
    differences = Counter()
    costs = Counter()
    with gzip.open(path, "rt", encoding="ascii") as stream:
        rows = csv.reader(stream, delimiter="\t")
        for _ in rows:
            fitted = [next(rows) for _ in range(8)]
            clocks, actions = {}, {}
            for _ in range(4):
                _, label, ns, *items = next(rows)
                fixed = int(label)
                clocks[fixed] = int(ns)
                actions[fixed] = []
                for item in items:
                    action, n, initial, recurrent = map(int, item.split(","))
                    if initial != 1 or n != recurrent or (fixed and n != fixed):
                        raise ValueError("fixed work changed")
                    costs[fixed] += initial + recurrent
                    actions[fixed].append(action)
            same_ns += clocks[36] == clocks[38]
            for old, new, last, fit in zip(
                actions[32], actions[36], actions[38], fitted, strict=True
            ):
                menus += 1
                changed += new != last
                if old != new:
                    critic = [round(16 * float(q) / 9) for q in fit[2].split(",")]
                    payments = list(map(int, fit[6].split(",")))
                    differences[
                        critic[old] - critic[new], payments[old] - payments[new]
                    ] += 1
    print("Post hoc comparison of fixed visits on", menus, "menus")
    for n in (32, 36, 38):
        d = n // 2
        print(
            n,
            "rows",
            costs[n],
            "implied depth",
            d,
            "critic weight",
            format((1 - 0.9**d) / (0.1 * d), ".6f"),
        )
    print(
        "Changed choices from 36 to 38 visits",
        changed,
        "| equal batch durations",
        same_ns,
    )
    print("Changed choices from 32 to 36 visits", sum(differences.values()))
    print("Old minus new hits in critic and payment samples, then menu count")
    for pair, count in sorted(differences.items()):
        print(*pair, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    describe(parser.parse_args().records / "panels.tsv.gz")
