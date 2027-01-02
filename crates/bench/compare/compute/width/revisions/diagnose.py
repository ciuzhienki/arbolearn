"""Explain changes in decisions with fixed historical jobs and a separate worker."""
# usage: python3 -BS diagnose.py STUDY (--variant CHANGE | --records DIR)

import argparse
import gzip
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT / "scripts"))

from measurement.catalog import MANIFEST, datasets, regular
from measurement.checkout import REVISIONS, export_sources, restore_revision
from measurement.repeat import environment, prepare
from measurement.storage import inspect

WIDTH = Path("bench/compare/compute/width")


def worker_tree(catalog, source, variant):
    worker = source.parent / "worker"
    worker.mkdir()
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(source / name, worker / name)
    for name in ("bench", "crates"):
        shutil.copytree(source / name, worker / name)
    if variant == "checkout":
        checkout = worker.parent / "checkout"
        export_sources(ROOT, list(catalog.values()), checkout, current=True)
        shutil.copytree(checkout / "src", worker / "src")
    else:
        shutil.copytree(source / "src", worker / "src")
        for change in REVISIONS:
            if change.name in (
                ("constant", "sum") if variant == "both" else (variant,)
            ):
                restore_revision(worker, change, forward=True)
    return worker


def collect(source, worker, study, original):
    env = environment(source, study, os.sched_getaffinity(0))
    binary = worker / "binary"
    records = worker / "records"
    lab = WIDTH / study

    def python(cwd, *args):
        return subprocess.run(
            [sys.executable, "-BS", *args],
            check=True,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
        ).stdout

    python(worker, lab / "build.py", "--work", binary)
    if study in ("siblings", "backups", "barriers"):
        python(source / lab, HERE / "trace.py", study, binary / "worker", records)
        return records

    if study == "defaults":
        # Preserve both the development choices and their blind extension.
        script = [lab / "stage.py", "--source", "--records", original]
        stages = ("dev", "validation", "blind-a", "blind-b")
    else:
        script = [lab / "review.py", "--source"]
        stages = ("development", "validation")
    records.mkdir()
    for stage in stages:
        jobs = python(source, *script, "--jobs", stage)
        run = subprocess.run(
            [binary / study],
            input=jobs,
            cwd=source,
            env=env,
            stdout=subprocess.PIPE,
            check=True,
        )
        (records / (stage + ".tsv.gz")).write_bytes(gzip.compress(run.stdout, mtime=0))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=sorted(rows.CHOICES))
    use = parser.add_mutually_exclusive_group(required=True)
    use.add_argument("--variant", choices=("sum", "constant", "both", "checkout"))
    use.add_argument("--records", type=Path)
    args = parser.parse_args()
    catalog = datasets(regular(ROOT / MANIFEST).read_bytes())
    group = catalog["compute-" + args.study]
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory).resolve()
        inspect(group, archive)
        original = archive / WIDTH / args.study / "records"
        if args.records:
            observed = args.records
        else:
            source = prepare(ROOT, catalog, args.study)
            worker = worker_tree(catalog, source, args.variant)
            observed = collect(source, worker, args.study, original)
        rows.compare(args.study, original, observed)


if __name__ == "__main__":
    main()
