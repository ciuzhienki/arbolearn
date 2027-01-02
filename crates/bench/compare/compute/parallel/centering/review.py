"""Verify the panels together and optionally rebuild every non-clock result."""

import argparse
from pathlib import Path

from analysis import tables
from capture import generate, read
from frozen import HERE, PANELS, TASKS, check, portable_check, reveal, sources
from ledger import tune


def stable(entry):
    def drop_timer(row):
        tokens = row.split()
        if tokens[0] == "TIME":
            tokens[4] = "elapsed"
        return tokens

    return entry["job"], [drop_timer(s) for s in entry["rows"]]


def compare(saved, replay):
    for old, new in zip(saved, replay, strict=True):
        check(stable(old) == stable(new), f"replay mismatch for {old['job'][:3]}")


def verify(records, keys, rates):
    heads, raw, groups = {}, {}, {}
    for panel in PANELS:
        header, raw[panel], jobs = read(records, panel, keys)
        heads[panel] = header
        if panel == "validation":
            check(tune(jobs) == rates.read_text(), "different validation choices")
        for task in TASKS:
            groups[panel, task] = [j for j in jobs if j.task == task]
    check(heads["a"]["host"] == heads["b"]["host"], "test workers differ")
    check(len({h["boards"] for h in heads.values()}) == 3, "duplicated board panel")
    return heads, [e for p in PANELS for e in raw[p]], groups


def check_or_write(data, out):
    if out:
        out.mkdir(parents=True, exist_ok=False)
    else:
        check(
            {file.name for file in (HERE / "tables").iterdir()} == set(data),
            "wrong table set",
        )
    for name, value in data.items():
        if out:
            with (out / name).open("x", encoding="ascii") as f:
                f.write(value)
        else:
            check(
                (HERE / "tables" / name).read_bytes() == value.encode("ascii"),
                f"different summary {name}",
            )


def run(args):
    sources()
    keys = reveal(args.keys)
    records = args.records.resolve()
    portable_check((records / "portable.out").read_bytes())
    heads, jobs, groups = verify(records, keys, args.rates)
    products = tables(groups)
    if args.replay:
        root = records.parents[1]
        _, hashes, new = generate(
            args.boards or root / "conditioning/records",
            args.weights or root / "neural/records/stations.f32",
            keys,
            PANELS,
            tests=True,
        )
        for name, header in heads.items():
            check(hashes[name] == header["boards"], "changed Go input")
        compare(jobs, new)
        print("Replayed all non-clock columns for", len(jobs), "jobs")
    check_or_write(products, args.output)
    print("Verified", len(jobs), "jobs and", len(products), "tables")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--records", type=Path, required=True)
    cmd.add_argument("--replay", action="store_true")
    cmd.add_argument("--keys", type=Path)
    cmd.add_argument("--boards", type=Path)
    cmd.add_argument("--weights", type=Path)
    cmd.add_argument("--rates", type=Path, default=HERE / "rates.tsv")
    choice = cmd.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true")
    choice.add_argument("--output", type=Path)
    run(cmd.parse_args())
