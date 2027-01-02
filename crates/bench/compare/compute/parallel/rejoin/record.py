"""Drive native workers with the same ordered stream of committed jobs."""
# usage: record.py --worker PATH --stage NAME --records DIR --salt PATH --permit PATH

import argparse
import gzip
import json
import platform
import resource
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = {"development": 16, "validation": 96}
BUDGETS = (32, 129)
TASKS = ("Cliff", "Lake")
METHODS = ("Plain", "Wave", "Join")
PASSES = 6


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data):
    return sha256(data).hexdigest()


def listing(root, paths):
    return "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(root)}\n" for p in sorted(paths)
    ).encode()


def salt_bytes(stage, text):
    salt = bytes.fromhex(text)
    hashes = json.loads((HERE / "commitments.json").read_bytes())
    require(
        len(salt) == 16
        and sha(salt) == hashes[stage]
        and len(set(hashes.values())) == 2,
        "uncommitted seed",
    )
    return salt


def jobs(stage, salt):
    yield ("fit",), ()
    used = set()
    for i in range(STAGES[stage]):
        prefix = salt + i.to_bytes(4, "big")

        def key(name, prefix=prefix):
            return int.from_bytes(sha256(prefix + name.encode()).digest()[:8], "big")

        walks = tuple(key(f"root/{k}") for k in range(4))
        seeds = {(t, n): key(f"plan/{t}/{n}") for t in range(2) for n in (0, 1)}
        inputs = {*walks, *seeds.values()}
        require(len(inputs) == 8 and not inputs & used, "duplicate input")
        used.update(inputs)
        yield ("start", i), (0, *walks)
        settings = [(t, b) for t in range(2) for b in (0, *BUDGETS)]
        for task, budget in sorted(settings, key=lambda s: key(f"job/{s}")):
            yield (
                ("run", i, task, budget),
                (
                    1,
                    task,
                    budget,
                    seeds[task, int(budget > 0)],
                    key(f"time/{task}/{budget}"),
                ),
            )


def inspect_lock():
    raw = (HERE / "freeze.json").read_bytes()
    lock = json.loads(raw)
    require(
        encode(lock) == raw
        and lock["collector"] == sha(Path(__file__).read_bytes())
        and lock["commitments"] == sha((HERE / "commitments.json").read_bytes()),
        "collector or seed commitment changed",
    )
    return sha(raw), lock


def selection(seal):
    raw = (HERE / "selection.json").read_bytes()
    saved = json.loads(raw)
    require(raw == encode(saved) and saved["freeze"] == seal, "changed selection")
    return saved, sha(raw)


def check_arch(stage, arch, fallback):
    expected = "x86_64" if stage == "development" else "aarch64"
    require(
        (arch == expected and fallback is None)
        or (
            stage == "validation"
            and arch == "x86_64"
            and isinstance(fallback, str)
            and fallback.strip()
        ),
        "incorrect stage architecture or missing fallback reason",
    )


def check_permit(data, stage, arch, seal, previous, binary):
    check_arch(stage, arch, data["fallback"])
    require(
        data["stage"] == stage
        and data["arch"] == arch
        and data["freeze"] == seal
        and data["selection"] == previous
        and data["attempt"] == 1
        and data["worker"] == binary,
        "invalid permit",
    )


def consume(permit, stage, arch, seal, previous, binary):
    raw = permit.read_bytes()
    data = json.loads(raw)
    require(encode(data) == raw, "invalid permit encoding")
    check_permit(data, stage, arch, seal, previous, binary)
    with permit.with_suffix(".used").open("xb") as out:
        out.write(raw)
    return data


def collect(worker, folder, stage, key, repeat=False, permit=None):
    seal, lock = inspect_lock()
    binary = sha(worker.read_bytes())
    arch = platform.machine()
    require(repeat or binary == lock["workers"][arch], "worker changed")
    previous = None
    if stage == "validation":
        saved, previous = selection(seal)
        require(saved["open"], "validation closed")
    if not repeat:
        require(permit is not None, "reservation required")
        check_permit(
            json.loads(permit.read_bytes()), stage, arch, seal, previous, binary
        )
    salt = salt_bytes(stage, key)
    folder.mkdir(exist_ok=True)
    head = folder / f"{stage}.json"
    path = folder / f"{stage}.jsonl.gz"
    require(not head.exists() and not path.exists(), "already collected")
    ticket = None if repeat else consume(permit, stage, arch, seal, previous, binary)
    tmp = Path(tempfile.mkdtemp(dir=folder.parent, prefix=stage + "-attempt-"))
    part, log = tmp / path.name, tmp / "worker.stderr"
    steps = 0
    label = proc = None
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = datetime.now(UTC)
    t0, c0 = time.monotonic_ns(), time.process_time_ns()
    try:
        with (
            part.open("xb") as raw,
            gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
            ) as stream,
            log.open("xb") as err,
            subprocess.Popen(
                [worker.resolve()],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
            ) as proc,
        ):
            for label, cmd in jobs(stage, salt):
                if cmd:
                    proc.stdin.write((" ".join(map(str, cmd)) + "\n").encode())
                    proc.stdin.flush()
                row = json.loads(proc.stdout.readline())
                if not cmd:
                    steps += row[2]
                    if stage == "validation":
                        require(
                            saved["actors"] == sha(encode(row[:2])),
                            "action tables changed",
                        )
                elif cmd[0] == 0:
                    steps += row[1] + row[3]
                else:
                    steps += PASSES * sum(sum(phases) for phases in row[0])
                stream.write(encode((label, cmd, row)))
            proc.stdin.close()
            require(not proc.stdout.read() and proc.wait() == 0, "worker failed")
        require(not log.stat().st_size, "unexpected diagnostic")
        wall, cpu = time.monotonic_ns() - t0, time.process_time_ns() - c0
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        child = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
        meta = {
            "stage": stage,
            "selection": previous,
            "started": started.isoformat(),
            "finished": datetime.now(UTC).isoformat(),
            "permit": ticket,
            "freeze": seal,
            "worker": binary,
            "steps": steps,
            "arch": arch,
            "system": platform.system(),
            "python": platform.python_version(),
            "elapsed_ns": wall,
            "cpu_ns": cpu,
            "worker_ns": round(child * 1e9),
            "peak_kib": after.ru_maxrss,
            "sha256": sha(part.read_bytes()),
        }
        require(
            (seal, lock) == inspect_lock() and binary == sha(worker.read_bytes()),
            "worker or metadata changed",
        )
        path.hardlink_to(part)
        with head.open("xb") as f:
            f.write(encode(meta))
        part.unlink()
        log.unlink()
        tmp.rmdir()
    except BaseException:
        (tmp / "failure.json").write_bytes(
            encode(
                {
                    "stage": stage,
                    "label": label,
                    "steps": steps,
                    "worker": binary,
                    "exit": proc.poll() if proc else None,
                    "elapsed_ns": time.monotonic_ns() - t0,
                }
            )
        )
        raise
    print(encode(meta).decode().strip(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=tuple(STAGES), required=True)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--salt", type=Path, required=True)
    cli.add_argument("--permit", type=Path, required=True)
    args = cli.parse_args()
    collect(
        args.worker,
        args.records,
        args.stage,
        args.salt.read_text().strip(),
        permit=args.permit,
    )
