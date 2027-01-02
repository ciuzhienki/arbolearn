# usage: python3 -BS review.py --records DIR [--summaries NEW_DIR] [--tune]
"""Rebuild forecasts, validation, exact scores, and the complete decision matrix."""

import argparse
import hashlib
import lzma
from collections import defaultdict
from pathlib import Path

from collect import HERE, PRELIM, ROOT, check, panels
from model import BUDGETS, SCHEDULES, require, series
from report import choices, compare, costs, profile, row, tune


def load(run, folder, streams):
    name, first, n = run
    require(first % 2 == n % 2 == 0, "bias balance")
    digest = hashlib.sha256()
    laws = tuple(SCHEDULES)[:3] if name in ("develop", "validate") else tuple(SCHEDULES)
    with lzma.open(folder / f"{name}.tsv.xz", "rb") as stream:

        def read():
            record = stream.readline()
            require(record.endswith(b"\n"), "missing or incomplete row")
            digest.update(record)
            return record

        for seed in range(first, first + n):
            for schedule in laws:
                try:
                    yield seed, schedule, tuple(series(seed, schedule, read))
                except ValueError as error:
                    raise ValueError(f"{name} {seed} {schedule} {error}") from error
        require(not stream.read(1), "extra rows")
    streams.append(f"{digest.hexdigest()}  {name}.tsv\n")


def expect(folder, runs):
    names = {f"{name}.tsv.xz" for name, _, _ in runs}
    files = {
        path.name
        for path in folder.iterdir()
        if path.is_file() and not path.is_symlink()
    }
    require(
        files == names and len(list(folder.iterdir())) == len(names),
        f"missing {sorted(names - files)} or extra records",
    )
    return names


def review(folder, tuning):
    check("source.sha256", ROOT)
    runs = PRELIM if tuning else panels()
    names = expect(folder, runs)
    if not tuning:
        check("selection.sha256", HERE)
        require(check("records.sha256", folder) == names, "record inventory")
    streams = []
    grid = row("stage", "budget", "method", "parameter", "observed")
    chosen = {}
    for run in runs[:2]:
        lines, chosen = tune(run[0], load(run, folder, streams))
        grid += lines
    output = {
        "grid.tsv": grid,
        "selection.tsv": choices(chosen),
        "preliminary.sha256": "".join(streams),
    }
    if tuning:
        return output
    for name, value in output.items():
        require((HERE / name).read_bytes() == value.encode(), f"changed tuning {name}")
    data = defaultdict(list)
    for run in runs[2:]:
        for _, law, batches in load(run, folder, streams):
            for n in BUDGETS:
                data[law, n].append(profile(n, law, batches, chosen))
    return {
        **output,
        **costs(runs),
        **compare(data),
        "streams.sha256": "".join(streams),
    }


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS review.py --records DIR [--summaries NEW_DIR] [--tune]"
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        output = review(args.records, args.tune)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, value in output.items():
            if args.summaries:
                (args.summaries / name).write_bytes(value.encode())
            else:
                require(
                    (HERE / name).read_bytes() == value.encode(),
                    f"difference in {name}",
                )
        if args.tune:
            print("Recomputed development and validation")
        else:
            print("Verified all four panels and 90 paired comparisons")
        print(output.get("decisions.tsv", output["selection.tsv"]), end="")
    except (OSError, EOFError, lzma.LZMAError, ValueError) as error:
        raise SystemExit(f"Drift review failed. {error}") from error


if __name__ == "__main__":
    main()
