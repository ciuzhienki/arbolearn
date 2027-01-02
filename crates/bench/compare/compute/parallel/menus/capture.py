"""Bind the binary pair and panel keys. Run one CPU process at a time."""

import argparse
import gzip
import os
import platform
import resource
import secrets
import subprocess
import sys
import time
from pathlib import Path

import build
import cases as c
import results


def unused(paths):
    c.require(
        all(not f.exists() and not f.is_symlink() for f in paths), "already registered"
    )


def verify_build(info):
    tools = info["toolchain"]
    flags = info["flags"]
    c.require(
        set(info)
        == {
            "ab",
            "ba",
            "core",
            "features",
            "libraries",
            "toolchain",
            "images",
            "flags",
            "client",
        }
        and set(info["libraries"]) == {"a", "b"}
        and info["images"] == [build.BEFORE, build.AFTER]
        and info["features"] == [build.CORE, list(build.FEATURES)]
        and info["client"] == build.client()
        and tools[0].startswith("rustc ")
        and all(ch not in str(tools) + str(flags) for ch in ("/", "\\"))
        and flags[0] == "--edition=2024"
        and flags[1].startswith("--target=")
        and f"host: {flags[1].split('=', 1)[1]}" in tools
        and flags[2:] == ["-Copt-level=3", "-Ccodegen-units=1", "-Cdebuginfo=0"],
        "toolchain",
    )
    ids = {info["ab"], info["ba"], info["core"], *info["libraries"].values()}
    c.require(
        len(ids) == 5
        and all(len(v) == 64 and bytes.fromhex(v).hex() == v for v in ids),
        "binary identity",
    )


def inventory(work):
    info = c.load(work / "build.json")
    verify_build(info)
    for pair in c.ORDERS:
        c.require(build.digest(work / pair) == info[pair], "worker changed")
        args = (work / f"{pair}.rsp").read_text().splitlines()
        paths = build.OLD["bindings"](args)
        c.require(
            set(paths) == {"arbolearn", "left", "right"} and len(args) == 9,
            "response file",
        )
        expected = dict(
            zip(
                ("left", "right"), (info["libraries"][arm] for arm in pair), strict=True
            )
        )
        expected["arbolearn"] = info["core"]
        c.require(
            {k: build.digest(Path(path)) for k, path in paths.items()} == expected,
            "wrong link order",
        )
    return info


CHECK = b"checked 17 menus, terminal cases, chance, targets and forced actions\n"


def check(work):
    """Use known inputs without generating keys or collecting panel times."""
    inventory(work)

    def verify(pair, args, expected):
        job = subprocess.run(
            [work / pair, *args], capture_output=True, timeout=180, check=True
        )
        c.require(job.stdout == expected and not job.stderr, "preflight failure")

    for pair in c.ORDERS:
        verify(pair, ["--check"], CHECK)
        for seed in (0, 1, 11, (1 << 64) - 1):
            shapes = "".join(f"{k} {c.profile(k, seed)[0]}\n" for k in c.CODES)
            verify(pair, ["--shapes", str(seed)], shapes.encode("ascii"))
    print("Both orders passed. Verified 17 menu shapes at four public seeds.")


def freeze(keys, work):
    unused(
        [
            keys,
            *[
                c.HERE / n
                for n in (
                    "binaries.json",
                    "commitments.json",
                    "source.sha256",
                    "started.json",
                    "reveals.json",
                    "records.sha256",
                )
            ],
        ]
    )
    binaries = inventory(work)
    data = {p: secrets.token_hex(32) for p in c.PANELS}
    c.derive(data)
    c.dump(keys, data)
    c.dump(c.HERE / "binaries.json", binaries)
    c.dump(c.HERE / "commitments.json", c.commitment(data))
    (c.HERE / "source.sha256").write_bytes(c.sources())


def host():
    fields = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(
        v.partition(":")[2].strip()
        for v in fields
        if v.startswith(("model name", "CPU part"))
    )
    cpus = os.sched_getaffinity(0)
    c.require(len(cpus) == 1, "pin the trial to one CPU")
    return {
        "architecture": platform.machine(),
        "processor": model,
        "os": platform.system(),
        "python": platform.python_version(),
        "logical_cpu": next(iter(cpus)),
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "load_start": os.getloadavg()[0],
    }


def stamp():
    return {
        n: build.digest(c.HERE / n)
        for n in ("binaries.json", "commitments.json", "source.sha256")
    }


def launch(work, pair, mode, request, origin, output):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic_ns() - origin
    out = output / "partial.stdout"
    err = output / "partial.stderr"
    with out.open("xb") as stdout, err.open("xb") as stderr:
        subprocess.run(
            [work / pair, mode],
            input=request,
            stdout=stdout,
            stderr=stderr,
            timeout=180,
            check=True,
        )
    end = time.monotonic_ns() - origin
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
    c.require(not err.stat().st_size, "unexpected worker diagnostics")
    data = out.read_bytes()
    return data, {
        "pair": pair,
        "start": start,
        "end": end,
        "cpu_ns": round(cpu_s * 1e9),
        "request": c.sha(request),
        "output": c.sha(data),
    }


def clear_verified(output):
    for name in ("partial.stdout", "partial.stderr"):
        (output / name).unlink()


def run(work, output, record, keys):
    c.checked(c.HERE / "source.sha256", c.sources())
    c.require(record == (keys is not None), "use --keys only with --record")
    reveal = c.HERE / "reveals.json"
    if record:
        unused([reveal, c.HERE / "records.sha256", c.HERE / "started.json"])
    values = c.load(keys if record else reveal)
    c.require(c.commitment(values) == c.load(c.HERE / "commitments.json"), "wrong keys")
    programs = inventory(work)
    if record:
        c.require(programs == c.load(c.HERE / "binaries.json"), "different build")
    output.mkdir(parents=True)
    info = {
        "host": host(),
        "build": programs,
        "source": build.digest(c.HERE / "source.sha256"),
        "checks": [],
        "jobs": [],
    }
    if record:
        # Exclusive creation binds even a failed first attempt to this registration.
        c.dump(c.HERE / "started.json", stamp())
    origin = time.monotonic_ns()
    payload = {}
    step = "checks"
    try:
        for pair in c.ORDERS:
            step = f"check-{pair}"
            check, meta = launch(work, pair, "--check", b"", origin, output)
            c.require(check == CHECK, "preflight failure")
            info["checks"].append(meta)
            clear_verified(output)
        for (panel, pair), cells in c.derive(values).items():
            step = f"{panel}-{pair}"
            raw, meta = launch(work, pair, "--panel", c.request(cells), origin, output)
            (output / f"{step}.txt.gz").write_bytes(gzip.compress(raw, mtime=0))
            info["jobs"].append(dict(meta, panel=panel))
            results.parse(cells, raw, pair)
            payload[panel, pair] = raw
            clear_verified(output)
        info["elapsed_ns"] = time.monotonic_ns() - origin
        info["host"]["load_end"] = os.getloadavg()[0]
        c.require(programs == inventory(work), "build changed during run")
        c.checked(c.HERE / "source.sha256", c.sources())
        results.analyze(values, payload)
    except BaseException as exc:
        info["failure"] = {
            "step": step,
            "reason": type(exc).__name__,
            "returncode": getattr(exc, "returncode", None),
            "elapsed_ns": time.monotonic_ns() - origin,
        }
        c.dump(output / "incomplete.json", info)
        raise
    c.dump(output / "runtime.json", info)
    if record:
        c.dump(reveal, values)
        (c.HERE / "records.sha256").write_bytes(c.w.listing(output, output.iterdir()))


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="mode", required=True)
    actions.add_parser("check").add_argument("work", type=Path)
    lock = actions.add_parser("freeze")
    lock.add_argument("keys", type=Path)
    lock.add_argument("--work", required=True, type=Path)
    play = actions.add_parser("run")
    play.add_argument("work", type=Path)
    play.add_argument("output", type=Path)
    play.add_argument("--record", action="store_true")
    play.add_argument("--keys", type=Path)
    a = cli.parse_args(argv)
    if a.mode == "check":
        check(a.work)
    elif a.mode == "freeze":
        freeze(a.keys, a.work)
    else:
        run(a.work, a.output, a.record, a.keys)


if __name__ == "__main__":
    main(sys.argv[1:])
