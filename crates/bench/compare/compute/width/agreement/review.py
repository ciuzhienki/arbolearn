"""Verify the measured decision panel or score a new run against its deterministic trace."""

import argparse
import json
from pathlib import Path

from agreement_data import read_panel
from compare import Report
from jobs import HERE, ROOT, SHARDS, collect, opening, require, sha


def verify_sources():
    lock = json.loads((HERE / "freeze.json").read_bytes())
    manifest = (HERE / "source.sha256").read_bytes()
    require(sha(manifest) == lock["sources"], "changed source inventory")
    for line in manifest.decode().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(
            path.is_file()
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


def schedules():
    disclosed = json.loads((HERE / "reveals.json").read_bytes())
    require(
        set(disclosed) in ({"development"}, {"development", "validation"}), "panels"
    )
    yield "development", "GS", opening("development", disclosed["development"])
    if "validation" in disclosed:
        item = disclosed["validation"]
        require(
            set(item) == {"families", "salt"} and item["families"] in ("G", "S", "GS"),
            "validation group",
        )
        yield "validation", item["families"], opening("validation", item["salt"])


def review(records, fresh=None):
    schedule = list(schedules())
    names = {f"{p}-{i}.tsv.gz" for p, _, _ in schedule for i in range(SHARDS)}
    raw = inventory(records, names)
    if fresh is None:
        require(raw == (HERE / "records.sha256").read_bytes(), "raw record checksum")
    report = Report()
    seen = set()
    hashes = {}
    for panel, families, salt in schedule:
        data, deterministic = read_panel(records, panel, salt, families, seen)
        hashes.update(deterministic)
        for group in data.values():
            report.score("screen" if panel == "development" else "validation", group)
    original = schedule[1][1] if len(schedule) > 1 else ""
    signatures = "".join(
        f"{h}  {name}\n" for name, h in sorted(hashes.items())
    ).encode()
    require(
        signatures == (HERE / "decisions.sha256").read_bytes(),
        "non-clock fields changed",
    )
    if fresh is None:
        require(
            report.advancing() == original, "validation schedule does not match screen"
        )
        for name, content in report.tables():
            require(content == (HERE / name).read_bytes(), "summary mismatch " + name)
        print(
            "Verified all decisions, labels, costs, tables and the validation schedule."
        )
    else:
        fresh.mkdir()
        for name, content in report.tables():
            (fresh / name).write_bytes(content)
        print("Verified deterministic decisions. New times and gates are separate.")
        print("Validation families from original timings", original or "none")
        print("Validation families from new timings", report.advancing() or "none")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--fresh", type=Path, metavar="NEW_TABLES")
    cli.add_argument("--worker", type=Path, metavar="EXECUTABLE")
    cli.add_argument("--threads", type=int, default=1, choices=range(1, SHARDS + 1))
    args = cli.parse_args()
    verify_sources()
    if args.worker:
        require(args.fresh is not None, "replay requires --fresh")
        args.records.mkdir()
        for panel, families, salt in schedules():
            collect(
                args.worker.resolve(), panel, salt, families, args.records, args.threads
            )
    review(args.records, args.fresh)


if __name__ == "__main__":
    main()
