"""Collect distinct phases or replay an exact archive without new transitions."""

import argparse
import lzma
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble import BLIND, HERE, SELECT, build, inventory, prior, require, seeds
from audit import BILL, decode
from compare import summarize, tune


def write(path, body):
    with path.open("x") as file:
        file.write(body)


def selection(phase, controls):
    if phase == "select":
        print(controls, end="")
        return
    require(
        (HERE / "selection.tsv").read_text() == controls
        and (HERE / "selection.sha256").read_text()
        == f"{prior.digest(controls.encode())}  selection.tsv\n",
        "unlocked selection",
    )


def run(opts, tmp, pool):
    root = opts.records
    phase = opts.phase
    source = (HERE / "source.sha256").read_text()
    require(source == inventory(), "source mismatch")
    keys = seeds(opts.seeds, SELECT if phase == "select" else SELECT | BLIND)
    if phase == "review":
        require(
            prior.archive(root) == (HERE / "records.sha256").read_text(),
            "archive mismatch",
        )
    else:
        root.mkdir(exist_ok=True, parents=True)
    program = build(tmp)
    bills = [BILL]
    clocks = [["phase", "tasks", "transitions", "nanoseconds"]]

    def panel(name, blocks, config):
        file = root / f"{name}.txt.xz"
        clock = root / f"{name}.ns"
        cmd = [program, str(keys[name]), str(blocks), config]
        if phase == "review" or (phase == "blind" and name in SELECT):
            text = lzma.decompress(file.read_bytes())
        else:
            start = perf_counter_ns()
            text = subprocess.check_output([*cmd, "generate"])
            elapsed = perf_counter_ns() - start
            with file.open("xb") as output:
                output.write(lzma.compress(text, preset=1))
            write(clock, f"{elapsed}\n")
        data, raw, ledger = decode(text, name, blocks)
        replay = subprocess.check_output([*cmd, "replay"], input=raw)
        require(text == replay, "full decision replay")
        timing = int(clock.read_text())
        require(timing > 0, "timing")
        stats = [
            name,
            (5 if name in SELECT else 7) * blocks,
            (458 if name in SELECT else 660) * blocks * 8,
            timing,
        ]
        return data, ledger, stats

    def pair(phases, config):
        jobs = [pool.submit(panel, name, n, config) for name, n in phases.items()]
        result = []
        for job in jobs:
            data, ledger, stats = job.result()
            bills.extend(ledger)
            clocks.append(stats)
            result.append(data)
        return result

    config, controls = tune(*pair(SELECT, "select"))
    selection(phase, controls)
    if phase == "select":
        return
    output = summarize(*pair(BLIND, config))
    output["charges.tsv"] = prior.table(bills)
    output["clocks.tsv"] = prior.table(clocks)
    require(source == inventory(), "source changed")
    if phase == "blind":
        output["records.sha256"] = prior.archive(root)
        opts.export.mkdir(exist_ok=True, parents=True)
        for file, body in output.items():
            write(opts.export / file, body)
        return
    for file, body in output.items():
        expected = (HERE / file).read_text()
        if phase == "repeat" and file == "clocks.tsv":

            def physical(t):
                return [row.rsplit("\t", 1)[0] for row in t.splitlines()]

            require(physical(body) == physical(expected), "physical count mismatch")
        else:
            require(body == expected, f"changed {file}")
    print(
        "Verified selection, all paid decisions, forward and backward scores, and summary tables."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--phase", choices=("select", "blind", "repeat", "review"), default="review"
    )
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    cli.add_argument("--export", type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    require(
        args.phase != "blind" or args.export is not None, "missing output directory"
    )
    with (
        TemporaryDirectory() as folder,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        run(args, Path(folder), pool)
