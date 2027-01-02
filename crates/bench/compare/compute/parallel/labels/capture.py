"""Build a short comparison with the ordinary example's local subprocess transport."""

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import re
import signal
import subprocess
import tarfile
import time
from pathlib import Path

MODES = {"local": ["--local"], "default": [], "audit": ["--audit"]}
ORDERS = ("ABR", "RBA", "BRA", "ARB", "RAB", "BAR")


def schedule():
    for mode in MODES:
        for arm in "AB":
            yield ("plain", mode, arm, -1, -1)
    for mode in MODES:
        for arm in "ABR":
            yield ("trace", mode, arm, -1, -1)
    for block, order in enumerate(ORDERS):
        names = list(MODES)
        k = block % 3
        for mode in names[k:] + names[:k]:
            for at, arm in enumerate(order):
                yield ("time", mode, arm, block, at)


def hashv(value):
    return hashlib.sha256(value).hexdigest()


def cleared(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def launch(worker, mode, base, env):
    with (
        base.with_suffix(".out").open("xb") as out,
        base.with_suffix(".err").open("xb") as err,
    ):
        start = time.monotonic_ns()
        proc = subprocess.Popen(
            [worker, *MODES[mode]],
            env=env,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            pid, status, usage = os.wait4(proc.pid, 0)
            elapsed = time.monotonic_ns() - start
            proc.returncode = os.waitstatus_to_exitcode(status)
            assert proc.pid == pid
        finally:
            if not cleared(proc.pid):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                for _ in range(20):
                    if cleared(proc.pid):
                        break
                    time.sleep(0.05)
                raise RuntimeError(("unexpected live process group", cleared(proc.pid)))
    return elapsed, round(1e9 * (usage.ru_utime + usage.ru_stime)), proc.returncode


def pack(records, path):
    """Keep the original filenames and bytes with neutral archive metadata."""
    files = {p.name: p.read_bytes() for p in sorted(records.iterdir())}
    files["records.sha256"] = listing(files)
    with (
        path.open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw) as zipped,
        tarfile.open(fileobj=zipped, mode="w|", format=tarfile.USTAR_FORMAT) as archive,
    ):
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def listing(files):
    return "".join(f"{hashv(files[k])}  {k}\n" for k in sorted(files)).encode()


def read_records(path):
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for item in archive:
            if (
                not item.isreg()
                or item.name in files
                or Path(item.name).name != item.name
            ):
                raise ValueError("invalid archive member")
            files[item.name] = archive.extractfile(item).read()
    if files.pop("records.sha256") != listing(files):
        raise ValueError("changed record")
    return files


def main(work, path):
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    affinity = sorted(os.sched_getaffinity(0))
    assert len(affinity) == 2 and os.nice(0) == 15
    keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "BLIS_NUM_THREADS",
    )
    for k in (
        *keys,
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BURN_NUM_THREADS",
        "MALLOC_ARENA_MAX",
        "RUST_TEST_THREADS",
    ):
        os.environ[k] = "1"
    path.mkdir()
    started = time.monotonic_ns()
    info = {
        "affinity": affinity,
        "nice": os.nice(0),
        "thread_env": {k: os.environ[k] for k in keys},
        "os": platform.platform(),
        "python": platform.python_version(),
        "start": time.time_ns(),
    }
    (path / "start.json").write_text(json.dumps(info, indent=2) + "\n")

    def timeout(signum, frame):
        raise TimeoutError("stopped by frozen time cap")

    signal.signal(signal.SIGALRM, timeout)
    log = (path / "calls.jsonl").open("x", buffering=1)
    reference = {}
    traced = {}
    n = workers = 0
    for n0, (kind, mode, arm, block, at) in enumerate(schedule()):
        left = 180 - (time.monotonic_ns() - started) * 1e-9
        assert left > 0
        stem = path / f"{n0:02d}"
        env = os.environ | {"ARM": arm}
        for name in ("TRACE", "SPAWNS"):
            env.pop(name, None)
        worker = work / (arm if kind == "plain" else "trace")
        if kind == "trace":
            env.update(
                TRACE=str(stem.with_suffix(".trace")),
                SPAWNS=str(stem.with_suffix(".workers")),
            )
        signal.setitimer(signal.ITIMER_REAL, min(45, left))
        elapsed, cpu, code = launch(worker, mode, stem, env)
        signal.setitimer(signal.ITIMER_REAL, 0)
        raw = stem.with_suffix(".out").read_bytes()
        stderr = stem.with_suffix(".err").read_bytes()
        record = {
            "id": n0,
            "mode": mode,
            "kind": kind,
            "arm": arm,
            "block": block,
            "at": at,
            "elapsed_ns": elapsed,
            "cpu_ns": cpu,
            "exit": code,
            "stdout_sha": hashv(raw),
            "empty_group": True,
        }
        if code:
            print(json.dumps(record), file=log)
            raise RuntimeError((stem, code, stderr[-500:]))
        if kind != "plain":
            [phases] = re.findall(rb"^PHASE (.+)$", stderr, re.MULTILINE)
            record["times"] = dict(json.loads(phases))
            stderr = re.sub(rb"^PHASE .+\n", b"", stderr, flags=re.MULTILINE)
        if kind == "trace":
            markers = stem.with_suffix(".workers")
            found = markers.read_bytes() if markers.exists() else b""
            assert found == b"W" * (0 if mode == "local" else 8)
            rawtrace = stem.with_suffix(".trace").read_bytes()
            record.update(workers=len(found), trace_sha=hashv(rawtrace))
            assert traced.setdefault(mode, rawtrace) == rawtrace, (
                stem,
                "trace mismatch",
            )
        print(json.dumps(record, separators=(",", ":")), file=log)
        assert reference.setdefault(mode, (raw, stderr)) == (raw, stderr), (
            stem,
            "text mismatch",
            stderr[-500:],
        )
        if mode != "local":
            workers += 8
        n += 1
        if n in (6, 15, 69):
            print(n, "parents complete", workers, "pipe workers expected", flush=True)
    log.close()
    assert n == 69
    info.update(
        wall_ns=time.monotonic_ns() - started, count=n, workers_by_schedule=workers
    )
    (path / "finished.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["wall_ns"] / 1e9, "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    output = args.path.resolve()
    output.mkdir(parents=True)
    records = output / "records"
    main(args.work.resolve(), records)
    pack(records, output / "records.tar.gz")
