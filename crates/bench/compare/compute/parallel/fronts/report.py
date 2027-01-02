"""Verify original records or reproduce from scratch without any archived inputs."""

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

from capture import HERE, ROOT, TASKS, collect, digest, read, request, require
from metrics import Results


def text(rows):
    def value(x):
        if isinstance(x, float):
            require(math.isfinite(x), "finite summary")
            return f"{x:.12g}"
        return str(x)

    require(all(len(row) == len(rows[0]) for row in rows), "table width")
    return "".join("\t".join(map(value, row)) + "\n" for row in rows)


def run(args):
    require(__debug__, "do not disable Python assertions")
    for line in (HERE / "source.sha256").read_text().splitlines():
        checksum, name = line.split("  ")
        require(checksum == digest(ROOT / name), f"source {name}")

    def save(name, data):
        path = HERE / name
        if args.issue and not path.exists():
            with path.open("x") as f:
                f.write(data)
        require(path.read_bytes() == data.encode(), f"summary {name}")

    records = args.records
    if args.build:
        records.mkdir(parents=True, exist_ok=True)
        require(not any(records.iterdir()), "nonempty record directory")
    result = Results()
    seen = set()
    observations = []
    files = []
    for stage, names in [
        ("development", ("development",)),
        ("validation", ("validation",)),
        ("blind", ("a", "b")),
    ]:
        tasks = result.eligible() if stage == "blind" else list(TASKS)
        if not tasks:
            break
        jobs = {}
        for name in names:
            opening = f"{name}.seeds"
            path = (args.issue or HERE) / opening
            jobs[name] = request(name, path, tasks, seen)
            save(opening, path.read_text())
            files.extend([name + ".txt.gz", name + ".json"])
        if args.build:
            for name, requests in jobs.items():
                collect(args.build / "fronts", records, name, requests)
        # Never decode the first blind panel before both captures finish.
        start = time.monotonic()
        cpu = time.process_time()
        cells = defaultdict(list)
        for name, requests in jobs.items():
            read(records, name, requests, cells, observations)
        result.update(
            stage, cells, [row for seq in jobs.values() for row in seq], tasks
        )
        if stage == "development":
            save("selection.tsv", text(result.tables["selection"]))
        if stage == "validation":
            save("screen.tsv", text(result.tables["gates"]))
        print(
            f"{stage} verified on {tasks} in {time.monotonic() - start:.3f} s ({time.process_time() - cpu:.3f} CPU)",
            flush=True,
        )
    save("observations.sha256", "".join(observations))
    for table, rows in result.tables.items():
        save(f"{table}.tsv", text(rows))
    checksum = "".join(f"{digest(records / file)}  {file}\n" for file in sorted(files))
    path = records / "records.sha256"
    if args.build:
        with path.open("x") as f:
            f.write(checksum)
    require(
        {p.name for p in records.iterdir()} == set(files) | {path.name},
        "record membership",
    )
    require(path.read_text() == checksum, "record integrity")
    if not args.retrained:
        save("receipt.sha256", digest(path) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--build", type=Path)
    cli.add_argument("--retrained", action="store_true")
    cli.add_argument(
        "--issue",
        type=Path,
        help="original collection only, directory of committed openings",
    )
    opt = cli.parse_args()
    require(not opt.issue or opt.build, "issuance requires collection")
    require(
        not opt.build or bool(opt.issue) != opt.retrained,
        "choose issuance or reproduction",
    )
    run(opt)
