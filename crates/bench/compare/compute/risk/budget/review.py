# usage: python3 -BS review.py --records DIR
"""Require all records and independently reconstruct the fitted policies and claims."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import quality
from bridge import BLIND, HERE, SELECT, digest, inventory, keys, require, table
from collect import selection
from evidence import COSTS, PREFIX, replay
from rules import STOP, USE, usage


def archive(folder):
    expected = {
        f"{panel}.{ext}"
        for panel in (*SELECT, *BLIND)
        for ext in ("csv.xz", "time.tsv")
    }
    require({x.name for x in folder.iterdir()} == expected, "missing or extra record")
    return "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(expected))


def review(folder, work, repeat=False, export=None):
    manifest = archive(folder)
    inventory()
    if not (repeat or export):
        require(manifest == (HERE / "records.sha256").read_text(), "changed records")
    seeds = keys(HERE / "seeds.tsv", (*SELECT, *BLIND))
    training, choice, charges, cross = selection(folder, work, seeds)
    print("Confirmed selection.", flush=True)
    blind, other, rest = replay(folder, work, seeds, BLIND, choice)
    print("Reconstructed policies, allocations, and outcomes.", flush=True)
    stops, details = usage(training | blind, choice)
    result = quality.summarize(blind, choice, work)
    result.update(
        {
            "records.sha256": manifest,
            "costs.tsv": table([COSTS.split(), *charges, *other]),
            "prefix.tsv": table([PREFIX.split(), *cross, *rest]),
            "usage.tsv": table([USE.split(), *details]),
            "stopping.tsv": table([STOP.split(), *stops]),
        }
    )
    for name, text in result.items():
        if export:
            export.mkdir(parents=True, exist_ok=True)
            with (export / name).open("x") as f:
                f.write(text)
            continue
        if repeat and name == "records.sha256":
            continue
        expected = (HERE / name).read_text()
        if repeat and name == "costs.tsv":

            def stable(s):
                return [r.split("\t")[:12] + r.split("\t")[-1:] for r in s.splitlines()]

            text, expected = map(stable, (text, expected))
        require(text == expected, f"changed {name}")
    print("Recomputed costs, summaries, and all paired tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="write new tables after replay")
    mode.add_argument(
        "--repeat", action="store_true", help="accept new timings from fresh collection"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        review(args.records, Path(tmp), args.repeat, args.export)
