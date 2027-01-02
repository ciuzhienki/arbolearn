# usage: python3 -BS collect.py --keys DIR [--commit | --phase PHASE --worker PATH --records DIR]
"""Open one authorized panel. Never fit a second copy to add an extra readout."""

import argparse
import gzip
import os
import platform
import resource
import secrets
import subprocess
import time
from pathlib import Path

import records
from design import (
    HERE,
    PHASES,
    build,
    require,
    reveal,
    roles,
    trials,
    verify,
)


def commit(folder):
    folder.mkdir(mode=0o700, exist_ok=False)
    seen = set()
    for phase in PHASES:
        root = secrets.token_bytes(32)
        list(roles(root, phase, seen))
        path = folder / (phase + ".seeds")
        path.write_text(root.hex() + "\n")
        print(build.digest(path.read_bytes()), "", path.name)


def usage():
    return resource.getrusage(resource.RUSAGE_CHILDREN)


def collect(args):
    verify()
    worker = args.worker.resolve()
    spec = (worker.parent / "worker.tsv").read_text().strip().split("\t")
    require(
        len(spec) == 3 and spec[0] == build.digest(worker.read_bytes()), "worker hash"
    )
    require(
        (worker.parent / "source.sha256").read_text() == build.source(), "worker inputs"
    )
    require(platform.system() == "Linux", "expected Linux getrusage units")
    env = os.environ | {
        "RAYON_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    phase = args.phase
    folder = args.records.resolve()
    seen = set()
    chosen = None
    if phase == PHASES[0]:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        require(
            {p.name for p in folder.iterdir()} == set(records.paths(PHASES[0])),
            "development panel required",
        )
        dev, chosen, test = records.phase_records(folder, PHASES[0], None, seen, True)
        require(test["status"] == "pass", "development screen stopped")
        require(all(run["host"][1:4] == spec for run in dev), "changed worker")
    lock = build.digest((HERE / "lock.sha256").read_bytes())
    attempt = folder / (phase + ".attempt")
    with attempt.open("x") as event:
        event.write(f"{time.time_ns()}\t{lock}\t{spec[0]}\n")
    try:
        execute(args, folder, seen, chosen, spec, worker, lock, env)
    except BaseException as error:
        with (folder / (phase + ".failure")).open("x") as fail:
            fail.write(f"{time.time_ns()}\t{type(error).__name__}\n")
        raise


def execute(args, folder, seen, chosen, spec, worker, lock, env):
    phase = args.phase
    root = reveal(args.keys, phase)
    (folder / (phase + ".seeds")).write_text(root.hex() + "\n")
    for i, seeds in enumerate(roles(root, phase, seen)):
        jobs = trials(chosen, seeds[-1])
        command = [worker, "trial", *map(str, seeds[:6]), *jobs]
        before = usage()
        start = time.perf_counter_ns()
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, check=True)
        elapsed = time.perf_counter_ns() - start
        after = usage()
        user = round(1e9 * (after.ru_utime - before.ru_utime))
        system = round(1e9 * (after.ru_stime - before.ru_stime))
        header = [
            "host",
            lock,
            *spec,
            platform.system(),
            platform.machine(),
            platform.python_version(),
            "1",
            elapsed,
            user,
            system,
            after.ru_maxrss,
        ]
        data = ("\t".join(map(str, header)) + "\n").encode() + result.stdout
        dest = folder / f"{phase}-{i}.tsv.gz"
        with dest.open("xb") as stream:
            stream.write(gzip.compress(data, compresslevel=4, mtime=0))
        receipt = records.read(dest, seeds, jobs, False)
        require(not receipt["failed"], "non-finite fit")
        print(
            phase, i, "fits", len(jobs), "seconds", round(elapsed / 1e9, 4), flush=True
        )
    verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--commit", action="store_true")
    mode.add_argument("--phase", choices=PHASES)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--records", type=Path)
    args = parser.parse_args()
    if args.commit:
        commit(args.keys)
    else:
        require(args.worker and args.records, "specify --worker and --records")
        collect(args)


if __name__ == "__main__":
    main()
