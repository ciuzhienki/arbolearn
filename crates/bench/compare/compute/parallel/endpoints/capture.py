"""Run the correctness block or both test panels. Leave existing records alone."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import (
    GO,
    NEURAL,
    PANELS,
    build,
    check,
    keyset,
    prepare,
    run,
    schedule,
    sha,
    verify_sources,
)
from receipts import validate


def entries(keys, names):
    return [x for x in schedule(keys) if x[0] in names]


def batch(worker, inputs, plan):
    jobs = []
    for panel, block, arm, args in plan:
        path = inputs[panel if arm == "boards" else "stations"]
        job = run(worker, path, arm, args)
        job["job"] = [panel, block, arm, list(args)]
        jobs.append(job)
    validate(jobs, plan)
    return jobs


def generate(boards, weights, keys, names, *, pin):
    verify_sources()
    plan = entries(keys, names)
    with TemporaryDirectory(prefix="arbolearn-endpoints-") as tmp:
        work = Path(tmp)
        inputs = prepare(work, boards.resolve(), weights.resolve(), names)
        worker, meta = build(work)
        if pin:
            check(meta["pinned_cpus"] == 1, "pin the process to one CPU")
        hashes = {k: sha(p) for k, p in inputs.items()}
        jobs = batch(worker, inputs, plan)
    verify_sources()
    return meta, hashes, jobs


def capture(args):
    names = PANELS[1:] if args.tests else PANELS[:1]
    files = {k: args.records / f"{k}.jsonl" for k in names}
    check(not any(p.exists() for p in files.values()), "refusing to overwrite")
    meta, hashes, jobs = generate(
        args.boards, args.weights, keyset(args.keys), names, pin=True
    )
    args.records.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        header = {
            "panel": name,
            "host": meta,
            "boards": hashes[name],
            "stations": hashes["stations"],
        }
        with path.open("x", encoding="ascii") as f:
            rows = [job for job in jobs if job["job"][0] == name]
            for row in [header, *rows]:
                print(
                    json.dumps(
                        row, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ),
                    file=f,
                )
        print(name, len(rows), sha(path))


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--boards", type=Path, default=GO)
    cmd.add_argument("--weights", type=Path, default=NEURAL)
    cmd.add_argument("--keys", type=Path)
    cmd.add_argument("--records", type=Path, required=True)
    cmd.add_argument("--tests", action="store_true", help="collect both test panels")
    capture(cmd.parse_args())


if __name__ == "__main__":
    main()
