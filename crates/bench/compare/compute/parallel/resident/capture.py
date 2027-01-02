"""Register a single hardware run or replay the revealed service requests separately."""

import argparse
import gzip
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import amend
import order
import study as s
from study import HERE, monitor, require


def verified_audit(folder, keys):
    import check
    import decisions
    import review

    boards, labels = s.inputs(folder / "initial/input")
    path = folder / "initial/audit"
    expected = {}
    setup, records, meta = check.read(
        path, order.requests("audit", keys), boards, labels, expected
    )
    review.resources(path, meta, setup, records, "audit")
    check.storage(expected)
    amend.explain(expected)
    # Check scoring and rendering without displaying or selecting on any result.
    outputs, _ = decisions.tables(expected, labels)
    for rows in outputs.values():
        review.tsv(rows)
    return expected


def bind(folder):
    prior = amend.initial(folder)
    require(
        order.committed(prior["keys"]) == s.read(HERE / "commitments.json")["keys"],
        "changed keys",
    )
    verified_audit(folder, prior["keys"])
    s.write(HERE / "source.sha256", s.sources())
    s.verify(prior["keys"])


def collect(worker, inputs, requests, folder, sampler):
    folder.mkdir()
    command = [
        "/usr/bin/time",
        "-f",
        "%U %S %M",
        "-o",
        folder / "cpu.txt",
        worker,
        "winograd",
        inputs / s.MODEL,
        inputs / s.BOARDS,
    ]
    data = order.commands(requests)
    meta = {
        "commands": order.digest(data),
        "before": subprocess.check_output(
            monitor.query(monitor.FIELDS), text=True
        ).strip(),
    }
    raw = folder / "raw"
    with (
        raw.open("xb") as out,
        (folder / "gpu.csv").open("xb") as gpu,
        (folder / "diagnostics").open("xb") as errors,
        (folder / "sensor").open("xb") as warnings,
    ):
        sensor = subprocess.Popen(
            [
                "taskset",
                "-c",
                str(sampler),
                *monitor.query(monitor.FIELDS),
                "-lms",
                "100",
            ],
            stdout=gpu,
            stderr=warnings,
        )
        try:
            now = time.monotonic_ns()
            meta["started"] = now
            result = subprocess.run(
                command, input=data, stdout=out, stderr=errors, check=False
            )
            meta["elapsed_ns"] = time.monotonic_ns() - now
            meta["exit"] = result.returncode
        finally:
            sensor.terminate()
            try:
                sensor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sensor.kill()
                sensor.wait()
                raise
            meta["sensor"] = sensor.returncode
    s.save(folder / "run.json", meta)
    result.check_returncode()
    require(meta["sensor"] in (-15, 0), "sampling failed")
    require((folder / "gpu.csv").stat().st_size, "no samples")
    for name in ("diagnostics", "sensor"):
        require(not (folder / name).stat().st_size, f"unexpected messages in {name}")
        (folder / name).unlink()
    dest = folder / "replies.jsonl.gz"
    with (
        raw.open("rb") as source,
        dest.open("xb") as compressed,
        gzip.GzipFile(
            filename="", fileobj=compressed, mode="wb", mtime=0, compresslevel=2
        ) as stream,
    ):
        shutil.copyfileobj(source, stream)
    with gzip.open(dest) as stream:
        import hashlib

        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == s.sha(raw),
            "compression failed",
        )
    raw.unlink()


def execute(worker, inputs, output, sampler):
    import check
    import review

    is_new = inputs is None
    if is_new:
        require(
            {p.name for p in output.iterdir()} == {"initial", "previous"},
            "timing destination already used",
        )
        prior = amend.initial(output)
        keys = prior["keys"]
        inputs = output / "initial/input"
    else:
        keys = s.read(HERE / "reveals.json")
    frozen = s.verify(keys)
    cpu = sorted(os.sched_getaffinity(0))
    require(
        len(cpu) == 1 and os.environ.get("RAYON_NUM_THREADS") == "1",
        "pin one CPU and set RAYON_NUM_THREADS=1",
    )
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu[0]}/topology")
    require(
        sampler >= 0
        and (siblings / "thread_siblings_list").read_text()
        != Path(
            f"/sys/devices/system/cpu/cpu{sampler}/topology/thread_siblings_list"
        ).read_text(),
        "place the sampler on a separate physical core",
    )
    boards, labels = s.inputs(inputs)
    identity = s.identity(worker)
    if is_new:
        require(
            all(identity[k] == frozen[k] for k in identity),
            "hardware or worker changed",
        )
        require(
            not any(
                (HERE / name).exists()
                for name in ("reveals.json", "records.sha256", "timing.json")
            ),
            "attempt already claimed",
        )
    if not is_new:
        output.mkdir(parents=True)
    stamp = {
        **identity,
        "cpu": cpu[0],
        "sampler": sampler,
        "python": platform.python_version(),
        "keys": keys,
        "source": s.sha(HERE / "source.sha256"),
        "utc_ns": time.time_ns(),
        "start": time.monotonic_ns(),
        "purpose": "registered" if is_new else "replay",
    }
    expected = {}
    if is_new:
        amend.same(prior, stamp)
        expected = verified_audit(output, keys)
        s.save(HERE / "timing.json", {k: v for k, v in stamp.items() if k != "keys"})
    active = "inputs"
    try:
        s.save(output / "session.json", stamp)
        if is_new:
            dest = inputs
        else:
            dest = output / "input"
            dest.mkdir()
            for item in s.files:
                shutil.copyfile(inputs / item, dest / item)
        s.inputs(dest)
        for active in order.JOBS[1:] if is_new else order.JOBS:
            requests = order.requests(active, keys)
            job = output / active
            collect(worker, dest, requests, job, sampler)
            setup, results, meta = check.read(job, requests, boards, labels, expected)
            review.resources(job, meta, setup, results, active)
            if active == "audit":
                check.storage(expected)
        active = "close"
        require(
            s.identity(worker) == identity
            and (not is_new or amend.initial(output) == prior)
            and s.verify(keys) == frozen,
            "study changed",
        )
        s.inputs(dest)
        s.save(
            output / "complete.json",
            {"finish": time.monotonic_ns(), "jobs": len(order.JOBS)},
        )
        review.verify(output, fresh=not is_new, pending=True)
        if is_new:
            s.write(HERE / "records.sha256", s.inventory(output))
            s.save(HERE / "reveals.json", keys)
    except BaseException as exc:
        failure = {"job": active, "exception": type(exc).__name__}
        s.save(output / "failed.json", failure)
        if is_new:
            s.save(
                HERE / "timing-failed.json",
                {**failure, "inventory": order.digest(s.inventory(output))},
            )
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    lock = sub.add_parser("bind")
    lock.add_argument("folder", type=Path)
    for name in ("timing", "replay"):
        run = sub.add_parser(name)
        run.add_argument("worker", type=Path)
        if name == "replay":
            run.add_argument("input", type=Path)
        run.add_argument("out", type=Path)
        run.add_argument("--sampler", type=int, required=True)
    args = cli.parse_args()
    if args.cmd == "bind":
        bind(args.folder)
    else:
        execute(args.worker, getattr(args, "input", None), args.out, args.sampler)
