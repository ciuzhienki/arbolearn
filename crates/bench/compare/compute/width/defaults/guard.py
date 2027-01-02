"""Verify the control transfer, distinct boards, and usable coverage units."""

import argparse
from collections import Counter
from pathlib import Path

from records import (
    CELLS,
    GRID,
    HERE,
    TEST,
    TRAIN,
    digest,
    effective,
    require,
    seeds,
    table,
)
from stage import extension, locked, source

PARTNER = HERE.parent / "controls/selection.tsv"
NAMES = ("selection.tsv", "ranking.tsv", "screen.tsv")


def partner(path):
    names = [s for s in path.read_text().splitlines() if s.split("\t")[0] == "Global"]
    require(len(names) == 1, "external global selection")
    _, code = names[0].split("\t")
    require(code in GRID, "external method")
    return f"Global\t{code}\t{digest(path.read_bytes())}\n"


def seal(path):
    source()
    data = {n: (HERE / n).read_text() for n in NAMES}
    text = (HERE / "selection.sha256").read_text()
    entries = {s.split()[1]: s.split()[0] for s in text.splitlines()}
    signatures = {p: entries[f"{p}.decisions"] for p in TRAIN}
    require(locked(data, signatures, NAMES) == text, "selection changed")
    picks = dict(r.split() for r in data["selection.tsv"].splitlines()[1:])
    data["transfer.tsv"] = partner(path)
    plans, active, tail = extension(picks, data)
    data["blind.sha256"] = locked(data, signatures, (*NAMES, "transfer.tsv"))
    return data, plans, active, tail


def duplicates(groups, keys):
    seedset = set()
    boards = set()
    previous = set()
    result = []
    for p in TRAIN + TEST:
        seen = Counter((r.own, r.other) for r in groups[p])
        for i in range(len(groups[p])):
            for value in seeds(p, keys[p], i):
                require(
                    value not in seedset and not 1270000 <= value < 1270128,
                    "seed collision",
                )
                seedset.add(value)
        overlap = sum(v for k, v in seen.items() if k in previous)
        old = sum(v for k, v in seen.items() if k in boards)
        result.append(
            (p, len(groups[p]), len(seen), len(groups[p]) - len(seen), overlap, old)
        )
        previous.update(seen)
        if p in TRAIN:
            boards.update(seen)
    return table(
        "panel roots distinct within_repeats earlier_panel training", result
    ), not any(r[-1] for r in result[2:])


def coverage(play):
    # Z has no paid child. Its empty mask has no coverage or selection denominator.
    if play.width == 0:
        return None
    return play.covered


def alias_rows(plans, active):
    result = []
    for cell in CELLS:
        names = {"Default": "T16", **{k: v[cell] for k, v in plans.items()}}
        effective_names = {k: effective(v, 11, cell[1]) for k, v in names.items()}
        for k, m in names.items():
            equivalent = ",".join(
                x
                for x, v in effective_names.items()
                if v == effective_names[k] and k != x
            )
            result.append(
                (*cell, k, m, effective_names[k], equivalent or "-", k in active)
            )
    return table("prior budget policy code effective equivalent extended", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partner", type=Path, default=PARTNER)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data, plans, active, tail = seal(args.partner)
    for n in ("transfer.tsv", "blind.sha256"):
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / n).open("x") as out:
                out.write(data[n])
        else:
            require((HERE / n).read_text() == data[n], "blind selection")
    print(alias_rows(plans, active), end="")
