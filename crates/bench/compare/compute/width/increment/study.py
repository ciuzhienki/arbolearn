# usage: study.py --records DIR [--stage selection|blind|resume] -- RUNNER...
"""Collect fresh panels, sealing the fixed schedules before either blind job."""

import argparse
import gzip
import json
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import verify as v
from measure import render
from plan import digest, require

SOURCE = v.HERE / "source.sha256"
FILES = {f"{p}.tsv.gz" for p in v.SIZES} | {"finalists.json", "selection.json"}


def verify_manifest(path, directory, expected=None):
    names = set()
    for line in path.read_text().splitlines():
        fingerprint, name = line.split("  ")
        target = directory / name
        require(
            name not in names and target.resolve().is_relative_to(directory.resolve()),
            "duplicate or invalid path",
        )
        require(
            target.is_file() and digest(target.read_bytes()) == fingerprint,
            f"changed {name}",
        )
        names.add(name)
    require(names and (expected is None or names == expected), "manifest membership")


def scores(pools):
    return {
        b: {
            name: statistics.fmean(
                values[i]
                for p in pools
                for values, i in zip(
                    p.labels["stable"], p.arms[b, name].actions, strict=True
                )
            )
            for budget, name in pools[0].arms
            if b == budget
        }
        for b in v.BUDGETS
    }


def rank(values, finalists):
    def choose(data):
        order = sorted(data, key=lambda code: (-data[code], code))
        return order[:2] if finalists else order[0]

    return {str(b): choose(data) for b, data in values.items()}


def selected(dev, val):
    best, chosen = rank(dev, True), rank(val, False)
    rows = [
        [
            b,
            shape,
            value,
            val[b].get(shape, "-"),
            int(shape in best[str(b)]),
            int(shape == chosen[str(b)]),
        ]
        for b in v.BUDGETS
        for shape, value in dev[b].items()
    ]
    return render(
        "extra_rows pairs_by_menu development validation advanced selected", rows
    )


def seal(folder, choices, finalists):
    stage = "finalists" if finalists else "selection"
    sources = [SOURCE, folder / "dev.tsv.gz"]
    if not finalists:
        sources.extend([folder / "finalists.json", folder / "validation.tsv.gz"])
    payload = {
        "rules": choices,
        "inputs": {path.name: digest(path.read_bytes()) for path in sources},
    }
    return folder / (stage + ".json"), json.dumps(
        payload, sort_keys=True, indent=2
    ) + "\n"


def locked(folder, choices, finalists, save=False):
    path, text = seal(folder, choices, finalists)
    if save:
        with path.open("x") as f:
            f.write(text)
    require(path.read_text() == text, "unsealed schedule or changed inputs")
    return choices


def source_panels(folder, salts, signature=None, collect=None):
    results = {}
    choices = {}
    for panel in ("dev", "validation"):
        if collect:
            collect(panel, choices)
        start = time.perf_counter()
        pools = list(
            v.read(
                folder / (panel + ".tsv.gz"), panel, salts[panel], choices, signature
            )
        )
        verified = time.perf_counter()
        candidates = scores(pools)
        finalists = panel == "dev"
        choices = locked(
            folder, rank(candidates, finalists), finalists, save=bool(collect)
        )
        results[panel] = pools
        if collect:
            print(
                panel,
                "replay seconds",
                f"{verified - start:.6f}",
                "selection and sealing seconds",
                f"{time.perf_counter() - verified:.6f}",
                flush=True,
            )
            print(panel, "sealed", choices, flush=True)
    return results, choices


def outstanding(folder, resume):
    # A completed panel is never opened for writing, including after an interruption.
    present = {x.name for x in folder.iterdir()}
    selection = FILES - {f"{p}.tsv.gz" for p in v.BLIND}
    if present == selection:
        if resume:
            require(
                any(folder.parent.glob(f"{folder.name}.blind-a.partial-*")),
                "no interruption to resume",
            )
        return v.BLIND
    require(
        resume and present == selection | {"blind-a.tsv.gz"},
        "incomplete selection or unexpected panel",
    )
    return ("blind-b",)


def run(folder, salts, stage, runner, compressed):
    verify_manifest(SOURCE, v.ROOT)
    require(bool(runner), "missing runner")
    recover = stage in ("blind", "resume")
    if recover:
        todo = outstanding(folder, stage == "resume")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        todo = v.BLIND

    def collect(panel, choices):
        path = folder / (panel + ".tsv.gz")
        job = ("\n".join(v.tasks(panel, salts[panel], choices)) + "\n").encode()
        start = time.monotonic()
        pending = Path(
            tempfile.mkdtemp(
                dir=folder.parent, prefix=f"{folder.name}.{panel}.partial-"
            )
        )
        output_file = pending / path.name
        if compressed:
            with output_file.open("xb") as out:
                subprocess.run(runner, input=job, stdout=out, check=True)
        else:
            raw = pending / (panel + ".raw")
            with raw.open("xb") as output:
                subprocess.run(runner, input=job, stdout=output, check=True)
            with (
                raw.open("rb") as stream,
                output_file.open("xb") as out,
                gzip.GzipFile(
                    fileobj=out, mode="wb", compresslevel=2, mtime=0
                ) as zipped,
            ):
                shutil.copyfileobj(stream, zipped)
            raw.unlink()
        path.hardlink_to(output_file)
        output_file.unlink()
        pending.rmdir()
        print(
            panel,
            "collection and storage seconds",
            f"{time.monotonic() - start:.3f}",
            flush=True,
        )

    _, chosen = source_panels(folder, salts, collect=None if recover else collect)
    if stage != "selection":
        for panel in todo:
            collect(panel, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--salts", type=Path, default=v.HERE / "seeds.json")
    parser.add_argument(
        "--stage", choices=["selection", "blind", "resume", "all"], default="all"
    )
    parser.add_argument(
        "--compressed", action="store_true", help="runner supplies a gzip stream"
    )
    parser.add_argument("runner", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    runner = args.runner[1:] if args.runner[:1] == ["--"] else args.runner
    run(args.records, v.salts(args.salts), args.stage, runner, args.compressed)
