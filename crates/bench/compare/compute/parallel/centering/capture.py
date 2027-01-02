"""Generate either validation or both held-out panels, preserving all earlier files."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from frozen import (
    BOARDS,
    HERE,
    MODEL,
    PANELS,
    ROOT,
    WEIGHTS,
    check,
    compile_cpu,
    previous,
    reveal,
    schedule,
    sha,
    sources,
)
from ledger import parse, tune


def stream(binary, files, job):
    panel, block, task, args = job
    inputs = files[panel if task == "boards" else "stations"]
    cmd = [binary, inputs, task, str(block), *map(str, args)]
    rows = subprocess.check_output(cmd, cwd=ROOT, text=True).splitlines()
    raw = {"job": job, "rows": rows}
    parse(raw, job)
    return raw


def generate(boards, weights, keys, panels, *, tests=False):
    digest = sources()
    plan = schedule(keys, panels)
    with TemporaryDirectory(prefix="arbolearn-centering-") as tmp:
        work = Path(tmp)
        files = previous.prepare(work, boards.resolve(), weights.resolve(), panels)
        binary, metadata = compile_cpu(work, tests=tests)
        if not tests:
            check(metadata["pinned_cpus"] == 1, "pin collection to one CPU")
        hashes = {key: sha(file) for key, file in files.items()}
        jobs = [stream(binary, files, job) for job in plan]
        check(
            hashes == {key: sha(file) for key, file in files.items()}, "input changed"
        )
    check(digest == sources(), "source changed")
    return metadata, hashes, jobs


def read(folder, panel, keys):
    lines = (folder / f"{panel}.jsonl").read_text(encoding="ascii").splitlines()
    header, *entries = map(json.loads, lines)
    check(header["panel"] == panel and header["stations"] == MODEL, "wrong panel/model")
    check(
        header["host"]["sources"] == sha(HERE / "sources.sha256"), "wrong worker inputs"
    )
    check(header["host"]["pinned_cpus"] == 1, "affinity missing")
    jobs = [
        parse(raw, job)
        for raw, job in zip(entries, schedule(keys, (panel,)), strict=True)
    ]
    return header, entries, jobs


def capture(args):
    panels = PANELS[1:] if args.tests else PANELS[:1]
    files = {name: args.records / f"{name}.jsonl" for name in panels}
    check(not any(x.exists() for x in files.values()), "refuse to replace samples")
    keys = reveal(args.keys)
    rates = args.rates or HERE / "rates.tsv"
    if args.tests:
        _, _, validation = read(args.records, "validation", keys)
        check(
            tune(validation) == rates.read_text(),
            "validate the frozen rates before testing",
        )
    else:
        check(not args.rates or not rates.exists(), "refuse to replace rates")
    metadata, hashes, jobs = generate(args.boards, args.weights, keys, panels)
    args.records.mkdir(parents=True, exist_ok=True)
    for panel, path in files.items():
        header = {
            "panel": panel,
            "host": metadata,
            "stations": hashes["stations"],
            "boards": hashes[panel],
        }
        selected = [row for row in jobs if row["job"][0] == panel]
        with path.open("x", encoding="ascii") as out:
            for row in (header, *selected):
                print(
                    json.dumps(
                        row, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ),
                    file=out,
                )
        print(panel, len(selected), sha(path))
    if not args.tests:
        chosen = tune(read(args.records, "validation", keys)[2])
        if args.rates:
            with rates.open("x", encoding="ascii") as out:
                out.write(chosen)
        else:
            check(rates.read_text() == chosen, "step selection changed")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--records", type=Path, required=True)
    cmd.add_argument("--keys", type=Path)
    cmd.add_argument("--boards", type=Path, default=BOARDS)
    cmd.add_argument("--weights", type=Path, default=WEIGHTS)
    cmd.add_argument(
        "--rates", type=Path, help="write and check fresh validation choices here"
    )
    cmd.add_argument("--tests", action="store_true")
    capture(cmd.parse_args())
