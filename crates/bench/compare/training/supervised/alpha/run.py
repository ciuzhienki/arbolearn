"""Collect the supervised CPU panel with the release defaults."""

import argparse
import hashlib
import itertools
import json
import lzma
import os
import random
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent
ARCHIVE = SOURCE / "archive" / "archive.py"
SEEDS = (1743101, 1743102, 1743103)
PATHS = ("eager", "plan")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) != 1:
        cli.error("bind the controller to a single logical CPU")
    worker = args.worker.resolve(strict=True)
    root = args.output
    root.mkdir(parents=True)
    sources = [worker] + [
        SOURCE / f for f in ("jax_peer.py", "panel.py", "_fixture.py")
    ]
    hashes = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sources
    )
    for path in PATHS:
        (root / path).mkdir()
        (root / path / "hashes").write_text(hashes)

    jobs = list(
        itertools.product(
            PATHS,
            SEEDS,
            ("ce", "soft", "mse", "joint"),
            ("tiny", "odd", "wide"),
            ("step", "group"),
        )
    )
    # Interleave plans and completion modes across the run.
    random.Random(SEEDS[0]).shuffle(jobs)
    failures = 0
    for i, (path, seed, objective, shape, mode) in enumerate(jobs, start=1):
        case = root / path / f"{seed}-{objective}-{shape}-{mode}"
        print(f"{i}/{len(jobs)} {path} {case.name}", flush=True)
        cmd = [
            sys.executable,
            "-B",
            SOURCE / "panel.py",
            worker,
            objective,
            shape,
            "--seed",
            str(seed),
            "--pairs",
            "2",
            "--repeat",
            "31",
        ]
        if mode == "group":
            cmd.append("--group")
        if path == "plan":
            cmd.append("--cpu-plan")
        with case.with_suffix(".json").open("xb") as stream:
            result = subprocess.run(cmd, stdout=stream, check=False)
        case.with_suffix(".exit").write_text(f"{result.returncode}\n")
        if result.returncode not in (0, 1):
            raise SystemExit(f"worker failure for {case} (exit {result.returncode})")
        report = json.loads(case.with_suffix(".json").read_bytes())
        expected = int(not (report["matched"] and report["trajectory_match"]))
        if expected != result.returncode:
            raise SystemExit(f"unexpected numerical verdict for {case}")
        failures += expected

    for path in PATHS:
        archive = root / f"{path}.jsonl"
        audit = [sys.executable, "-BS", ARCHIVE, archive]
        subprocess.run([*audit, "--pack", root / path], check=True)
        subprocess.run([*audit, "--raw", root / path], check=True)
        archive.with_suffix(".jsonl.xz").write_bytes(
            lzma.compress(archive.read_bytes())
        )
    print(f"{failures} numerical failures in {len(jobs)} cases")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
