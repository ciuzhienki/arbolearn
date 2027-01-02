"""Verify the measured decision panel or score a new run against its deterministic trace."""

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import decode
from design import HERE, ROOT, SHARDS, SIZES, checked, require, schedule, script, sha
from report import Report


def verify_sources():
    lock = json.loads((HERE / "freeze.json").read_bytes())
    manifest = (HERE / "source.sha256").read_bytes()
    require(sha(manifest) == lock["sources"], "changed source inventory")
    for name in ("protocol.md", "commitments.json"):
        require(sha((HERE / name).read_bytes()) == lock[Path(name).stem], name)
    for line in manifest.decode().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(
            path.is_relative_to(ROOT)
            and path.is_file()
            and path.resolve() == path
            and sha(path.read_bytes()) == expected,
            "missing or changed source " + name,
        )


def files_at(path):
    require(
        path.is_dir() and not path.is_symlink(), f"missing records directory {path}"
    )
    files = set()
    for f in path.iterdir():
        require(f.is_file() and not f.is_symlink(), "foreign record " + f.name)
        files.add(f.name)
    return files


def inventory(path, names):
    require(files_at(path) == set(names), "partial or unexpected records")
    return "".join(
        f"{sha((path / n).read_bytes())}  {n}\n" for n in sorted(names)
    ).encode()


def panels():
    keys = json.loads((HERE / "reveals.json").read_bytes())
    require(set(keys) in (set(SIZES) - {"validation"}, set(SIZES)), "panel release")
    occupied = set()
    return {
        stage: schedule(checked(stage, keys[stage]), n, occupied)
        for stage, n in SIZES.items()
        if stage in keys
    }


def collect(worker, plans, destination, threads):
    def run(job):
        stage, shard = job
        result = subprocess.run(
            [worker],
            input=script(plans[stage][shard]),
            stdout=subprocess.PIPE,
            check=True,
        )
        with TemporaryDirectory(dir=destination) as work:
            path = Path(work) / "ready"
            path.write_bytes(gzip.compress(result.stdout, compresslevel=4, mtime=0))
            os.link(path, destination / f"{stage}-{shard}.tsv.gz")

    with ThreadPoolExecutor(threads) as pool:
        for stage in plans:
            list(pool.map(run, [(stage, i) for i in range(SHARDS)]))


def checksums(pairs):
    return "".join(
        f"{checksum}  {name}\n" for name, checksum in sorted(pairs.items())
    ).encode()


def review(records, plans, fresh):
    names = {f"{p}-{i}.tsv.gz" for p in plans for i in range(SHARDS)}
    raw = inventory(records, names)
    if fresh is None:
        require(raw == (HERE / "records.sha256").read_bytes(), "raw records")
    report = Report()
    seen, decisions = set(), {}
    for stage, shards in plans.items():
        groups, hashes = decode.read(stage, shards, records, seen)
        report.inspect(stage, groups)
        decisions.update(hashes)
    require(
        checksums(decisions) == (HERE / "decisions.sha256").read_bytes(),
        "non-clock fields differ",
    )
    planned = "validation" in plans
    triggered = any(report.routes)
    if fresh is None:
        require(planned == triggered, "screen and validation do not agree")
        for name, data in report.export().items():
            require((HERE / name).read_bytes() == data, "changed table " + name)
        print(
            "Verified sources, original records, decisions, labels, costs, gates and tables."
        )
    else:
        fresh.mkdir()
        for name, data in report.export().items():
            (fresh / name).write_bytes(data)
        print("Verified deterministic fields. Time and gates use fresh observations.")
        print("Original and new validation triggers", planned, triggered)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--fresh", type=Path, metavar="NEW_TABLES")
    cli.add_argument("--worker", type=Path, metavar="EXECUTABLE")
    cli.add_argument("--threads", type=int, default=1, choices=range(1, SHARDS + 1))
    args = cli.parse_args()
    verify_sources()
    plans = panels()
    if args.worker:
        require(args.fresh is not None, "replay requires --fresh")
        args.records.mkdir()
        collect(args.worker.resolve(), plans, args.records, args.threads)
    review(args.records, plans, args.fresh)


if __name__ == "__main__":
    main()
