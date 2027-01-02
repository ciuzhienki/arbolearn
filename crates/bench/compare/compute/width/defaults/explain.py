"""Explain severe losses after the registered comparison, retaining ties."""

import argparse
import gzip
from collections import Counter
from pathlib import Path

from guard import PARTNER, seal
from records import HERE, SHORT, TEST, require, table
from review import check, inputs, lock


def boards(path):
    snap = None
    with gzip.open(path, "rt", encoding="ascii") as src:
        for line in src:
            k = line.split()
            if k[0] == "W":
                if snap is not None:
                    yield snap
                labels = dict(
                    tuple(map(int, pair.split(":"))) for pair in k[5].split(",")
                )
                moves = {}
                snap = labels, moves
            elif k[1] == "1":
                moves[int(k[2]), k[3]] = int(k[4]), int(k[5], 16)
    if snap is not None:
        yield snap


def losses(labels, candidate, baseline):
    a, visited = candidate
    x = labels[a]
    y = labels[baseline[0]]
    require(visited & (1 << a), "recommendation not visited")
    best = max(v for m, v in labels.items() if visited & (1 << m))
    row = Counter(n=1, gain=x - y, changes=int(a != baseline[0]))
    if y - x == 2:
        row.update(severe=1, missed=1 - best, within=best + 1)
        row[{-1: "loss", 0: "draw", 1: "win"}[best]] = 1
    if x - y == 2:
        row["reverse"] = 1
    return row


def explain(folder):
    counts = {}
    for p in TEST:
        for i, (labels, moves) in enumerate(boards(folder / f"{p}.tsv.gz")):
            for b, name in ((32, "Q2"), (128, "P4")):
                actual = name if len(labels) > int(name[1]) else name[0] + "16"
                x = moves[b, actual]
                for base in ("T16", name[0] + "16"):
                    # In the extension P16 is physically present only as a narrow-board alias.
                    if base == "P16" and i >= SHORT:
                        continue
                    detail = losses(labels, x, moves[b, base])
                    for panel in (p, "both"):
                        counts.setdefault((panel, b, name, base), Counter()).update(
                            detail
                        )
    keys = [
        "n",
        "changes",
        "gain",
        "severe",
        "reverse",
        "loss",
        "draw",
        "win",
        "missed",
        "within",
    ]
    rows = []
    for line in (HERE / "harm.tsv").read_text().splitlines()[1:]:
        fields = line.split()
        if fields[0] == "Local" and fields[1].startswith("1."):
            b = int(fields[1][2:])
            key = (fields[2], b, "Q2" if b == 32 else "P4", "T16")
            c = counts[key]
            require(
                tuple(c[k] for k in ("n", "changes", "severe", "reverse"))
                == tuple(int(fields[i]) for i in (3, 4, 9, 8)),
                "harm count",
            )
    for target, c in sorted(counts.items()):
        require(c["loss"] + c["draw"] + c["win"] == c["severe"], "partition")
        require(c["missed"] + c["within"] == 2 * c["severe"], "point loss")
        rows.append((*target, *(c[k] for k in keys)))
    return table("panel budget choice base " + " ".join(keys), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--source", action="store_true", required=True)
    opts = parser.parse_args()
    files, plans, active, _ = seal(PARTNER)
    check(files)
    require(
        "Local" in active
        and "Transfer" in active
        and plans["Local"][1, 32] == "Q2"
        and plans["Local"][1, 128] == "P4"
        and plans["Transfer"][1, 32] == "Q32",
        "changed choices",
    )
    check({"analysis.sha256": lock()})
    inputs(opts.records, True)
    summary = explain(opts.records)
    check({"explain.tsv": summary})
    print(summary, end="")
