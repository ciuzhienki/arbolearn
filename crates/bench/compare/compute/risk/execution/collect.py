# usage: python3 -BS collect.py --records DIR --jobs FILE
"""Prepare selection records, both sealed panels, and the compact timing input."""

import argparse
import lzma
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import clockwork
import study


def selection(folder, work, seeds):
    data, receipt = study.replay(folder, work, study.SELECT, seeds)
    choices, summary = study.select(data)
    seal = study.HERE / "selection.sha256"
    choice = study.HERE / "selection.tsv"
    study.require(
        summary == choice.read_text()
        and seal.read_text() == f"{study.digest(choice)}  selection.tsv\n",
        "different fixed selection",
    )
    return choices, receipt


def decks(folder):
    """Read only what the timer needs. Full review reconstructs this input independently."""
    data = defaultdict(list)
    for panel in study.BLIND:
        with lzma.open(folder / f"{panel}.csv.xz") as src:
            for row in src:
                if row.startswith(b"case,"):
                    _, i, b, c, h, _ = row.split(b",")
                    views = {}
                    data[panel, int(b), int(c)].append((int(i), float(h), views))
                elif row.startswith(
                    (b"policy,Primitive,", b"policy,Suffix,", b"policy,G")
                ):
                    _, k, p, _ = row.split(b",", 3)
                    views[k.decode()] = (p.decode(),)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=study.HERE / "seeds.tsv")
    parser.add_argument(
        "--phase", choices=("select", "blind", "repeat"), default="repeat"
    )
    parser.add_argument("--jobs", type=Path)
    args = parser.parse_args()
    study.inventory()
    keys = study.keys(
        args.seeds,
        study.SELECT
        if args.phase == "select"
        else (*study.SELECT, *study.BLIND, "execution"),
    )
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if args.phase == "select":
            study.collect(study.build(stage), args.records, keys, study.SELECT)
            checked, _ = study.replay(args.records, stage, study.SELECT, keys)
            print(study.select(checked)[1], end="")
        else:
            if not args.jobs:
                parser.error("provide a path for the timing input with --jobs")
            binary = None
            if args.phase == "repeat":
                binary = study.build(stage)
                study.collect(binary, args.records, keys, study.SELECT)
            selected, _ = selection(args.records, stage, keys)
            study.collect(
                binary or study.build(stage), args.records, keys, study.BLIND, selected
            )
            with args.jobs.open("x") as output:
                output.writelines(
                    clockwork.jobs(decks(args.records), selected, keys["execution"])
                )
    study.inventory()
