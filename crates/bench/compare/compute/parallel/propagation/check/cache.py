"""Read every used cache word on a fresh upload, after poison and after reuse."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jobs
from compact.build_scalar import build, paired
from records import layout
from stress.compare import FIXTURE, specs


def suite(original):
    prior = jobs.HERE
    try:
        key = jobs.verify_inputs()
        if not original:
            jobs.HERE = prior / "compact"
            key = jobs.verify_inputs()
        entries = jobs.requests(key)
    finally:
        jobs.HERE = prior
    if not original:
        entries.extend(specs())
    return entries


def prepare(source, work, original, stage_only):
    paired.ROOT = source
    paired.CATALOG = source / "bench/measurements"
    paired.PATCH = paired.CATALOG / "propagation.patch"
    work.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        paired.HERE = Path(folder)
        driver = paired.HERE / "driver"
        shutil.copytree(HERE.parent / "driver", driver)
        shutil.copyfile(HERE / "measure.rs", driver / "measure.rs")
        if not original:
            path = driver / "experiment.rs"
            data = path.read_text()
            part = '                    "dense" => true,'
            jobs.require(data.count(part) == 1, "changed generator")
            path.write_text(data.replace(part, FIXTURE + part))
        build(work, stage_only, original)


def check(output, entries):
    lines = output.splitlines()
    jobs.require(len(lines) == 2 * len(entries), "incomplete run")
    rows = words = 0
    for i, (name, _, b, t, _, _, g, l, p, _) in enumerate(entries):
        _, _, n = layout(b, t, float(g), float(l), p)
        active = n - b * (1 + p)
        jobs.require(lines[2 * i].startswith(f"work\t{name}\t"), "missing cross-check")
        expected = f"cache\t{name}\t{b * t}\t{active}"
        jobs.require(lines[2 * i + 1] == expected, f"bad coverage for {name}")
        rows += b * t
        words += active
    return len(entries), rows, words


def run(source, work, original, stage_only):
    entries = suite(original)
    prepare(source, work, original, stage_only)
    if stage_only:
        return
    binary = work / "propagation"
    output = subprocess.check_output(
        [binary, "1"], input=jobs.lines(entries), text=True
    )
    cases, rows, words = check(output, entries)
    print(
        f"{cases} cases, {rows} rows and {words} consumed words per schedule and pass"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="export for compute-propagation")
    parser.add_argument("work", type=Path, help="new build directory")
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    run(
        args.source.resolve(strict=True),
        args.work.resolve(),
        args.original,
        args.stage_only,
    )
