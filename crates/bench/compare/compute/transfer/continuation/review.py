# usage: python3 -BS review.py --records DIR [--tune] [--every-world] [--summaries NEW_DIR]
"""Rebuild the continuation comparison independently from the signed-off records."""

import argparse
import hashlib
import lzma
import struct
from collections import defaultdict
from pathlib import Path

from analysis import compare, costs, grid, row
from collect import PRELIM, inventory, panels, sources
from scoring import HERE, require, series


def expect(folder, runs):
    names = {f"{tag}.tsv.xz" for tag, _, _ in runs}
    items = list(folder.iterdir())
    files = {f.name for f in items if f.is_file() and not f.is_symlink()}
    require(
        names == files and len(names) == len(items),
        f"expected {sorted(names)}, missing {sorted(names - files)} or extra records",
    )
    return names


def records(folder, run, digests, every):
    tag, first, n = run
    blind = tag in ("a", "b")
    digest = hashlib.sha256()
    with lzma.open(folder / f"{tag}.tsv.xz", "rb") as f:

        def read():
            record = f.readline()
            require(record.endswith(b"\n"), "missing batch or line ending")
            digest.update(record)
            return record

        for seed in range(first, first + n):
            for law in ("sudden", "noisy") if blind else ("sudden",):
                try:
                    yield law, tuple(series(seed, law, blind, read, every))
                except ValueError as error:
                    raise ValueError(f"{tag} {seed} {law} {error}") from error
        require(not f.read(1), "extra rows")
    digests.append(f"{digest.hexdigest()}  {tag}.tsv\n")


def rebuild(folder, tuning, every):
    sources()
    runs = PRELIM if tuning else panels()
    names = expect(folder, runs)
    if not tuning:
        require(inventory("records.sha256", folder) == names, "record inventory")
    digests = []
    table = row("panel", "visits", "method", "observed")
    choices = {}
    for run in runs[:2]:
        samples = [trial for _, trial in records(folder, run, digests, every)]
        rows, choices = grid(run[0], samples)
        table += rows
    output = {
        "grid.tsv": table,
        "selection.tsv": row("visits", "selected")
        + "".join(row(*v) for v in choices.items()),
        "preliminary.sha256": "".join(digests),
    }
    if tuning:
        return output
    for name, text in output.items():
        require(
            (HERE / name).read_bytes() == text.encode(), f"changed selection {name}"
        )
    data = defaultdict(list)
    for run in runs[2:]:
        for law, trial in records(folder, run, digests, every):
            data[law].append(trial)
    output.update(compare(data, choices))
    output.update(costs(runs))
    output["streams.sha256"] = "".join(digests)
    return output


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS review.py --records DIR [--tune] [--every-world] [--summaries NEW_DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument(
        "--every-world",
        action="store_true",
        help="also regenerate all paired uniform worlds and their action differences",
    )
    args = parser.parse_args()
    try:
        report = rebuild(args.records, args.tune, args.every_world)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, text in report.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require((HERE / name).read_bytes() == text.encode(), f"changed {name}")
        if args.tune:
            print("Checked development and validation")
        else:
            print("Checked all four panels, 80 means, and 160 severe bounds")
        if args.every_world:
            print("Replayed all uniform trials")
        print(report.get("decisions.tsv", report["selection.tsv"]), end="")
    except (OSError, EOFError, lzma.LZMAError, ValueError, struct.error) as error:
        raise SystemExit(f"Continuation review failed. {error}") from error


if __name__ == "__main__":
    main()
