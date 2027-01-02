"""Collect exact work counters and timings independently of the scorer."""

import gzip
import json
import platform
import resource
import subprocess
import tempfile
import time
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
STAGES = {"development": 16, "validation": 128}
METHODS = ("Plain", "Scan", "Dense", "ScanStop", "DenseStop")
WIDTHS = (8, 32)
RATES = (1, 4)
PASSES = 6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data):
    return sha256(data).hexdigest()


def listing(root, paths):
    return "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(root)}\n" for p in sorted(paths)
    ).encode()


def sources():
    paths = [
        HERE / "protocol.md",
        HERE / "commitments.json",
        *HERE.glob("*.rs"),
        *HERE.glob("*.py"),
    ]
    paths.extend(
        HERE.parent / "storage" / n
        for n in ("world.rs", "inputs.rs", "oracle.py", "panel.py", "recount.py")
    )
    paths.extend(ROOT.glob("src/**/*.rs"))
    paths.extend(
        (HERE.parent / n).resolve()
        for n in (
            "segments/build.py",
            "../width/redraw/build.py",
            "../width/redraw/redraw.rs",
            "../width/prediction/build.py",
        )
    )
    return listing(ROOT, paths)


def frozen():
    raw = (HERE / "freeze.json").read_bytes()
    lock = json.loads(raw)
    src = sources()
    require(
        lock["source"] == sha(src)
        and src == (HERE / "source.sha256").read_bytes()
        and lock["protocol"] == sha((HERE / "protocol.md").read_bytes()),
        "source change",
    )
    return sha(raw), lock


def checked(stage, key):
    salt = bytes.fromhex(key)
    hashes = json.loads((HERE / "commitments.json").read_bytes())
    require(
        len(salt) == 16
        and sha(salt) == hashes[stage]
        and len(set(hashes.values())) == 2,
        "salt",
    )
    return salt


def jobs(stage, salt):
    yield ("size",), ("size",), 1
    roots = []
    used = set()
    for i in range(STAGES[stage]):
        prefix = salt + i.to_bytes(4, "big")

        def key(name, prefix=prefix):
            return int.from_bytes(sha256(prefix + name.encode()).digest()[:8], "big")

        j = key("state") % 2048
        state = (6 * (j // 512), j // 16 % 32, j // 2 % 8, j % 2)
        roots.append(state)
        order = tuple(sorted(range(8), key=lambda a: key(f"action{a}")))
        rng, private = key("planner"), key("simulator")
        require(rng != private and not {rng, private} & used, "duplicate block key")
        used.update((rng, private))
        settings = [(w, r, l) for w in WIDTHS for r in RATES for l in (0, 1)]
        for w, rate, layout in sorted(settings, key=lambda x: key(f"config{x}")):
            timing = key(f"time/{rate}/{w}/{layout}")
            yield (
                ("query", i, w, rate, layout),
                ("query", *state, rate, w, layout, private, rng, timing, *order),
                len(METHODS) + w,
            )
    for i, state in enumerate(roots):
        for rate in RATES:
            yield ("cold", i, rate), ("cold", *state, rate), 2
    for t in (0, 6, 12, 18):
        for rate in RATES:
            yield ("table", t, rate), ("table", t, 0, 0, 0, rate), 513


def collect(worker, folder, stage, key, selection=None, repeat=False):
    seal, lock = frozen()
    binary = sha(worker.read_bytes())
    require(repeat or binary == lock["worker"], "worker changed")
    salt = checked(stage, key)
    folder.mkdir(exist_ok=True)
    path = folder / f"{stage}.jsonl.gz"
    require(
        not path.exists() and not (folder / f"{stage}.json").exists(),
        "records already exist",
    )
    tmp = Path(tempfile.mkdtemp(dir=folder.parent, prefix=stage + "-attempt-"))
    part = tmp / path.name
    log = tmp / "worker.stderr"
    steps = 0
    label = None
    proc = None
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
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
                text=True,
            ) as proc,
        ):
            for label, cmd, n in jobs(stage, salt):
                proc.stdin.write(" ".join(map(str, cmd)) + "\n")
                proc.stdin.flush()
                rows = [proc.stdout.readline().strip() for _ in range(n)]
                require(all(rows), "missing worker result")
                if label[0] == "query":
                    steps += PASSES * sum(
                        sum(map(int, line.split()[4:28]))
                        for line in rows[: len(METHODS)]
                    )
                elif label[0] != "size":
                    steps += PASSES * int(rows[0].split()[0])
                stream.write(encode((label, cmd, rows)))
            proc.stdin.write("memory\n")
            proc.stdin.close()
            peak = int(proc.stdout.readline())
            require(not proc.stdout.read() and proc.wait() == 0, "worker failed")
        require(not log.stat().st_size, "unexpected worker output")
    except BaseException:
        failure = {
            "stage": stage,
            "job": label,
            "returncode": proc.returncode if proc else None,
            "complete_steps": steps,
            "elapsed_ns": time.monotonic_ns() - t0,
            "freeze": seal,
            "worker": binary,
        }
        (tmp / "failure.json").write_bytes(encode(failure))
        raise
    path.hardlink_to(part)
    part.unlink()
    log.unlink()
    tmp.rmdir()
    wall, cpu = time.monotonic_ns() - t0, time.process_time_ns() - c0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    child = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    meta = {
        "stage": stage,
        "worker": binary,
        "freeze": seal,
        "selection": selection,
        "elapsed_ns": wall,
        "cpu_ns": cpu,
        "worker_ns": round(child * 1e9),
        "rss_kib": after.ru_maxrss,
        "worker_peak_kib": peak,
        "charged": steps,
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "sha256": sha(path.read_bytes()),
    }
    require(
        (seal, lock) == frozen() and binary == sha(worker.read_bytes()),
        "change during run",
    )
    with (folder / f"{stage}.json").open("xb") as out:
        out.write(encode(meta))
