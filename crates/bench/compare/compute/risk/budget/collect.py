# usage: python3 -BS collect.py --records DIR --phase select|blind|repeat
"""Lock the validation choices before generating a blind stream."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import bridge
from bridge import BLIND, HERE, SELECT, digest, inventory, keys, require
from evidence import replay
from rules import choose


def selection(folder, work, seeds):
    data, costs, prefix = replay(folder, work, seeds, SELECT)
    choice, report = choose(data)
    path = HERE / "selection.tsv"
    seal = HERE / "selection.sha256"
    require(
        report == path.read_text()
        and seal.read_text() == f"{digest(path)}  selection.tsv\n",
        "selection has changed",
    )
    return data, choice, costs, prefix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--phase", choices=("select", "blind", "repeat"), required=True)
    args = parser.parse_args()
    inventory()
    seeds = keys(args.seeds, SELECT if args.phase == "select" else (*SELECT, *BLIND))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        program = bridge.build(work)
        if args.phase != "blind":
            bridge.collect(program, args.records, seeds, SELECT)
        if args.phase == "select":
            data, _, _ = replay(args.records, work, seeds, SELECT)
            print(choose(data)[1], end="")
        else:
            _, choices, _, _ = selection(args.records, work, seeds)
            bridge.collect(program, args.records, seeds, BLIND, choices)
    inventory()
