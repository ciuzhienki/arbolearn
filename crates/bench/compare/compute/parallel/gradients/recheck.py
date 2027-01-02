"""Review the saved records on CPUs, without collecting or retraining."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print("Checking", script, flush=True)
    subprocess.run([sys.executable, "-BS", HERE / script, *args], check=True)


def review(records, work, jobs):
    inputs = work / "input"
    inputs.mkdir()
    validation = inputs / "validation.jsonl"
    for group in ("validation", "a0", "a1", "b0", "b1"):
        run(
            "records.py",
            "--records",
            records,
            "--group",
            group,
            "--device",
            inputs / f"{group}.jsonl",
        )
    run("student/evaluate.py", "--records", records)
    run("student/ranking.py", "--records", records, "--check")
    run("bounded/cross.py", "--records", records)
    for script, name in (("review", "device"), ("delivery/audit", "delivery")):
        run(
            f"device/{script}.py",
            "--records",
            records / name,
            "--validation",
            validation,
        )
    run("device/delivery/flow.py", "--record", records / "flow.json")
    for case in ("joint", "shared"):
        run(
            "bounded/audit.py",
            "--records",
            records / case,
            "--inputs",
            inputs,
            *(["--shared"] if case == "shared" else []),
        )
    replay = work / "replay"
    options = ["--records", records, "--jobs", str(jobs)]
    run("study.py", *options, "--output", replay)
    run("report.py", "--validation", replay)
    run("bounded/review.py", *options)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("supply a positive CPU count")
    with TemporaryDirectory() as tmp:
        review(args.records.resolve(strict=True), Path(tmp), args.jobs)
