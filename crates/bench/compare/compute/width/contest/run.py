"""Run development, freeze both settings, and verify two fresh panels."""

import argparse
import gzip
import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from means import validate
from replay import (
    FIXED,
    GAMES,
    SIZES,
    E,
    U,
    check_seeds,
    inputs,
    read,
    require,
    select,
    sha,
    text_json,
)


def snapshot():
    times = [
        resource.getrusage(x) for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    ]
    return (
        time.monotonic_ns(),
        *(
            round(1e9 * sum(getattr(t, name) for t in times))
            for name in ("ru_utime", "ru_stime")
        ),
    )


def run(exe, data):
    return subprocess.run([exe], input=data, stdout=subprocess.PIPE, check=True).stdout


def compress(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(data, compresslevel=3, mtime=0))


def shard(exe, path, batch):
    index, data = batch
    output = path / f"batch-{index}.part"
    with output.open("xb") as stream:
        subprocess.run([exe], input=data, stdout=stream, check=True)
    return output


def collect(work, path, salts, panel, methods, workers):
    tasks = list(inputs(salts, panel, methods))
    batches = []
    for start in range(0, len(tasks), 64):
        batch = tasks[start : start + 64]
        batches.append("".join(job + "\n" for _, _, job in batch).encode())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(
            pool.map(
                lambda batch: shard(work / "contest", path, batch), enumerate(batches)
            )
        )
    compress(path / f"{panel}.tsv.gz", b"".join(chunk.read_bytes() for chunk in chunks))
    for chunk in chunks:
        chunk.unlink()


def oracle(work, path, panel, roots):
    inputs, expected = [], []
    for task in GAMES:
        jobs, labels = zip(*(r.oracle() for r in roots if r.task == task), strict=True)
        inputs.append("".join(jobs).encode())
        expected.append("".join(labels).encode())
    results = []
    for task, data, correct in zip(GAMES, inputs, expected, strict=True):
        actual = run(work / task, data)
        require(actual == correct, f"{panel} {task} independent labels")
        results.append(actual)
    validate(roots)
    compress(path / f"{panel}.oracle.gz", b"".join(results))


def verify(work, path, salts, panel):
    methods = json.loads((path / "frozen.json").read_text())["chosen"]
    roots = list(read(path, salts, panel, (*FIXED, *methods)))
    oracle(work, path, panel, roots)


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify", choices=("a", "b"))
    args = parser.parse_args()
    if args.smoke:
        SIZES.update(dict.fromkeys(SIZES, 4))
    work = args.work.resolve()
    path = args.records.resolve()
    salts = json.loads((path / "seeds.json").read_text())
    check_seeds(salts)
    registration = json.loads((path / "registration.json").read_text())
    for file in ("run.py", "replay.py", "means.py"):
        require(
            sha(Path(__file__).with_name(file).read_bytes())
            == registration["runner"][file],
            file,
        )
    for binary in ("contest", *GAMES):
        require(
            sha((work / binary).read_bytes()) == registration["binary"][binary], binary
        )
    require(sha(text_json(salts).encode()) == registration["seeds"], "commitment")
    if args.verify:
        verify(work, path, salts, args.verify)
        return
    with (path / "clocks.tsv").open("x") as out:
        out.write("phase\twall_ns\tuser_ns\tsystem_ns\tworkers\n")
        last = snapshot()

        def phase(tag):
            nonlocal last
            now = snapshot()
            counts = "\t".join(str(t - s) for s, t in zip(last, now, strict=True))
            out.write(f"{tag}\t{counts}\t{args.workers}\n")
            out.flush()
            print(tag, counts, flush=True)
            last = now

        jobs = "".join(
            "\t".join(row.split("\t")[:2]) + "\n"
            for panel in SIZES
            for _, _, row in inputs(salts, panel, ())
        )
        openings = run(work / "contest", jobs.encode())
        require(sha(openings) == registration["openings"], "opening commitment")
        require(
            len(set(openings.splitlines())) == 2 * sum(SIZES.values()),
            "duplicate opening",
        )
        phase("openings")
        collect(work, path, salts, "dev", (*FIXED, *E, *U), args.workers)
        phase("dev")
        dev, chosen = select(path, salts, True)
        oracle(work, path, "dev", dev)
        phase("lock")
        for panel in ("a", "b"):
            collect(work, path, salts, panel, chosen, args.workers)
            phase(panel)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:

            def check(panel):
                subprocess.run(
                    [
                        sys.executable,
                        "-BS",
                        Path(__file__).resolve(),
                        "--work",
                        work,
                        "--records",
                        path,
                        "--verify",
                        panel,
                        *(["--smoke"] if args.smoke else []),
                    ],
                    check=True,
                )

            list(pool.map(check, ("a", "b")))
        phase("audit")


if __name__ == "__main__":
    main()
