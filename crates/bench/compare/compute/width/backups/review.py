"""Verify the original archive or rerun its schedule with separate clocks."""
# usage: python3 -BS review.py --records DIR [--worker WORKER --fresh TABLES]

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from read import stage
from report import Report
from study import HERE, ROOT, SIZES, TASKS, decode, plans, require, script, sha


def sources():
    meta = json.loads((HERE / "freeze.json").read_bytes())
    manifest = (HERE / "source.sha256").read_bytes()
    require(meta["sources"] == sha(manifest), "source inventory changed")
    for field, filename in (
        ("protocol", "protocol.md"),
        ("commitments", "commitments.json"),
    ):
        require(meta[field] == sha((HERE / filename).read_bytes()), field)
    for line in manifest.decode("ascii").splitlines():
        digest, rel = line.split("  ", 1)
        path = ROOT / rel
        require(
            path.is_relative_to(ROOT)
            and path.is_file()
            and path.resolve() == path
            and sha(path.read_bytes()) == digest,
            "unexpected source " + rel,
        )
    return meta


def checksums(values):
    return "".join(f"{v}  {k}\n" for k, v in sorted(values.items())).encode("ascii")


def inventory(folder, schedule):
    expected = {file + ".tsv.gz" for file in schedule}
    require(
        folder.is_dir() and not folder.is_symlink(), "missing or linked records folder"
    )
    paths = list(folder.iterdir())
    require(
        all(f.is_file() and not f.is_symlink() for f in paths),
        "foreign or linked record",
    )
    require(expected == {f.name for f in paths}, "incomplete or unexpected archive")
    return checksums({p.name: sha(p.read_bytes()) for p in paths})


def collect(worker, folder, schedule):
    folder.mkdir()
    for name, batch in schedule.items():
        data = subprocess.run(
            [worker.resolve()], input=script(batch), stdout=subprocess.PIPE, check=True
        )
        (folder / (name + ".tsv.gz")).write_bytes(
            gzip.compress(data.stdout, compresslevel=4, mtime=0)
        )


def measure(folder, schedule, locked):
    seen, hashes, panels = set(), {}, []
    report = Report()
    try:
        for name, count in SIZES.items():
            groups = stage(name, schedule, folder, seen, hashes)
            for units in groups.values():
                require(
                    [x.unit.index for x in units] == list(range(count)),
                    "incomplete stage",
                )
            if name == "dev":
                require(report.choices(groups) == locked, "selection changed")
            report.add(name, groups)
            if name in ("a", "b"):
                panels.append(groups)
        report.add("blind", {task: panels[0][task] + panels[1][task] for task in TASKS})
        report.finish()
        return checksums(hashes), report.export()
    finally:
        decode.panels.close()
        decode.boxes.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--worker", type=Path)
    p.add_argument("--fresh", type=Path)
    a = p.parse_args()
    require(bool(a.worker) == bool(a.fresh), "supply worker and fresh tables together")
    sources()
    schedule = dict(plans(HERE / "reveals.json"))
    if a.worker:
        collect(a.worker, a.records, schedule)
    files = inventory(a.records, schedule)
    if not a.worker:
        require(files == (HERE / "records.sha256").read_bytes(), "raw archive mismatch")
    digests, tables = measure(a.records, schedule, (HERE / "selected.tsv").read_bytes())
    require(digests == (HERE / "decisions.sha256").read_bytes(), "decision mismatch")
    if a.fresh:
        a.fresh.mkdir()
        for name, data in tables.items():
            (a.fresh / name).write_bytes(data)
        print(
            "Verified replay and all non-clock fields. Recomputed times are separate."
        )
    else:
        for name, data in tables.items():
            require(data == (HERE / name).read_bytes(), "changed " + name)
        print(
            "Verified the source, full archive, choices, labels, paired work and tables."
        )


if __name__ == "__main__":
    main()
