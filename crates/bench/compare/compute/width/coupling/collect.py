"""Send a stripped worker and synthetic jobs. The worker has no exact evaluator."""

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter_ns


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def document(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def pack(items, stream):
    with tarfile.open(fileobj=stream, mode="w|") as tar:
        for name, data in sorted(items.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))


def unpack(stream, expected):
    result = {}
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for item in tar:
            check(
                item.isfile() and item.name in expected and item.name not in result,
                "unexpected item",
            )
            result[item.name] = tar.extractfile(item).read()
    check(set(result) == expected, "archive inventory")
    return result


def status():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return [
        perf_counter_ns(),
        round(u.ru_utime * 1e6),
        round(u.ru_stime * 1e6),
        u.ru_maxrss,
    ]


def serve():
    jobs = unpack(sys.stdin.buffer, {"test", "a", "b", "worker", "frozen.json"})
    frozen = jobs.pop("frozen.json")
    check(
        json.loads(frozen)["hashes"] == {n: sha(data) for n, data in jobs.items()},
        "transfer",
    )
    output = {"frozen.json": frozen}
    times = {}
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "worker"
        exe.write_bytes(jobs.pop("worker"))
        exe.chmod(0o700)
        for panel in ("test", "a", "b"):
            before = status()
            raw = subprocess.run(
                [exe], input=jobs[panel], stdout=subprocess.PIPE, check=True
            ).stdout
            after = status()
            check(raw.count(b"\n") == 11 * jobs[panel].count(b"\n"), "incomplete run")
            output[panel + ".gz"] = gzip.compress(raw, compresslevel=2, mtime=0)
            times[panel] = {
                "worker_ns": after[0] - before[0],
                "user_us": after[1] - before[1],
                "system_us": after[2] - before[2],
                "peak_kib": after[3],
                "check_compress_ns": perf_counter_ns() - after[0],
            }
    check(not Path(tmp).exists(), "cleanup")
    output["times.json"] = document(
        {
            "panels": times,
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
            "libc": platform.libc_ver(),
            "affinity": len(os.sched_getaffinity(0)),
        }
    )
    output["complete.json"] = document({n: sha(b) for n, b in output.items()})
    pack(output, sys.stdout.buffer)


def verify_inputs(root=None):
    import plan

    for line in (plan.HERE / "source.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        path = plan.HERE.parents[5] / name
        if name.startswith("src/"):
            if root is None:
                continue
            path = root / name
        check(sha(path.read_bytes()) == expected, f"input changed {name}")


def prepare(worker, archive, source):
    import plan

    verify_inputs(source or plan.HERE.parents[5])
    results = {"worker": worker.read_bytes(), **plan.payload()}
    for token in (Path.home(), plan.HERE, worker.parent):
        check(str(token.resolve()).encode() not in results["worker"], "path in worker")
    results["frozen.json"] = document(
        {
            "hashes": {n: sha(b) for n, b in results.items()},
            "source": sha((plan.HERE / "source.sha256").read_bytes()),
        }
    )
    with archive.open("xb") as f:
        pack(results, f)
    print(sha(results["frozen.json"]), "frozen.json")


OUTPUT = {"test.gz", "a.gz", "b.gz", "frozen.json", "complete.json", "times.json"}


def restore(archive, out):
    with archive.open("rb") as f:
        records = unpack(f, OUTPUT)
    check(
        json.loads(records["complete.json"])
        == {n: sha(b) for n, b in records.items() if n != "complete.json"},
        "completion",
    )
    out.mkdir()
    for name, data in records.items():
        (out / name).write_bytes(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    commands.add_parser("serve")
    prep = commands.add_parser("prepare")
    prep.add_argument("worker", type=Path)
    prep.add_argument("package", type=Path)
    prep.add_argument("--source", type=Path)
    save = commands.add_parser("restore")
    save.add_argument("archive", type=Path)
    save.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.cmd == "serve":
        serve()
    elif args.cmd == "prepare":
        prepare(args.worker, args.package, args.source)
    else:
        restore(args.archive, args.out)
