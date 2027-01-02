"""Verify the original archive or regenerate all eligible stages using the frozen weights."""

import argparse
import math
import time
from pathlib import Path

from evidence import HERE, ROOT, Panel, collect, digest, requests, require
from scores import Results
from witness import Witness


def text(rows):
    def value(x):
        if isinstance(x, float):
            require(math.isfinite(x), "finite summary")
            return f"{x:.12g}"
        return str(x)

    require(all(len(row) == len(rows[0]) for row in rows), "column count")
    return "".join("\t".join(map(value, row)) + "\n" for row in rows)


def run(opt):
    require(__debug__, "use Python assertions")
    for entry in (HERE / "source.sha256").read_text().splitlines():
        expected, path = entry.split("  ")
        require(digest(ROOT / path) == expected, f"changed {path}")

    def save(filename, content):
        path = HERE / filename
        if opt.issue and not path.exists():
            with path.open("x") as file:
                file.write(content)
        require(path.read_bytes() == content.encode(), f"summary {filename}")

    expected = None if opt.retrained else (HERE / "worker.sha256").read_text().strip()
    if opt.build:
        current = digest(opt.build / "forecast")
        require(not expected or current == expected, "original worker digest")
        expected = current
    folder = opt.records
    if opt.build:
        folder.mkdir(parents=True, exist_ok=True)
        require(not any(folder.iterdir()), "output must be empty")
    witness = Witness(opt.weights) if opt.weights else None
    result = Results()
    seen = set()
    names = []
    hashes = []
    for stage, parts in (
        ("development", ["development"]),
        ("validation", ["validation"]),
        ("blind", ["a", "b"]),
    ):
        if stage == "blind" and not any(result.routes):
            break
        work = {}
        for item in parts:
            seedfile = f"{item}.seeds"
            opening = (opt.issue or HERE) / seedfile
            work[item] = list(requests(item, opening, seen))
            save(seedfile, opening.read_text())
            names.extend([f"{item}.txt.gz", f"{item}.json"])
        # Both held-out runs have to finish before any action is decoded.
        if opt.build:
            for item, jobs in work.items():
                collect(opt.build, opt.weights, folder, item, jobs)

        start, clock = time.monotonic(), time.process_time()
        panel = Panel(witness)
        for item, jobs in work.items():
            panel.read(folder, item, jobs, hashes)
        if expected is None:
            expected = next(iter(panel.workers))
        require(panel.workers == {expected}, "different workers across stages")
        result.update(stage, panel)
        if stage == "development":
            for name in ("selection", "sensitivity"):
                save(name + ".tsv", text(result.tables[name]))
        if stage == "validation":
            save("screen.tsv", text(result.tables["routes"]))
        print(
            f"{stage} verified {len(panel.maps)} maps in {time.monotonic() - start:.3f} s ({time.process_time() - clock:.3f} CPU)",
            flush=True,
        )
    save("observations.sha256", "".join(hashes))
    for key, rows in result.tables.items():
        if opt.retrained and key in ("latency", "preparation"):
            continue
        save(f"{key}.tsv", text(rows))
    checksums = "".join(f"{digest(folder / f)}  {f}\n" for f in sorted(names))
    lock = folder / "records.sha256"
    if opt.build:
        with lock.open("x") as file:
            file.write(checksums)
    require(
        {p.name for p in folder.iterdir()} == set(names) | {lock.name},
        "record membership",
    )
    require(lock.read_text() == checksums, "record hashes")
    if not opt.retrained:
        save("receipt.sha256", digest(lock) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--build", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--retrained", action="store_true")
    cli.add_argument(
        "--issue", type=Path, help="first run only, directory of committed openings"
    )
    args = cli.parse_args()
    require(
        bool(args.build) == bool(args.weights),
        "collection needs build and weights together",
    )
    require(not args.issue or args.build, "issuance needs collection")
    require(
        not args.build or bool(args.issue) != args.retrained,
        "choose one generation mode",
    )
    run(args)
