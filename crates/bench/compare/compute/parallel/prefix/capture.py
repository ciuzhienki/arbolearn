"""Register a crossed build, check both probes, then run the sixteen serial groups."""

import argparse
import gzip
import platform
import secrets
import subprocess
import time
from pathlib import Path

import build
import panels as p
import results
from crossover import capture as prior

schedule, unused = prior.schedule, prior.unused


def check_build(identity):
    p.require(
        set(identity) == {"workers", "pairs", "probes", "toolchain"}, "build fields"
    )
    prior.check_build({key: identity[key] for key in ("workers", "pairs")})
    probes = identity["probes"]
    p.require(
        set(probes) == set(results.PROBES)
        and all(prior.digest(value) for value in probes.values())
        and len(set(probes.values()) | set(identity["workers"].values())) == 6,
        "probe identities",
    )
    tools = identity["toolchain"]
    common = tools["common"]
    p.require(
        set(tools) == {"rustc", "common", "library", "binary"}
        and len(common) == 6
        and tools["rustc"].startswith("rustc ")
        and all(
            char not in tools["rustc"] + common[1] for char in ("/", "\\", "\n", "\r")
        )
        and tools["library"] == list(build.LIB_FLAGS)
        and tools["binary"] == list(build.BIN_FLAGS)
        and common[0] == "--edition=2024"
        and common[1].startswith("--target=")
        and common[2:]
        == [
            '--cfg=feature="cuda"',
            "-Copt-level=3",
            "-Cdebuginfo=0",
            "-Ccodegen-units=1",
        ],
        "compiler settings",
    )


def inventory(work):
    programs, pairs = {}, {}
    for arm, name in build.RESPONSES.items():
        folder = work / arm
        programs[f"games-{arm}"] = folder / "worker"
        if arm in results.PROBES:
            programs[f"probe-{arm}"] = folder / "probe"
        path = folder / f"{name}.rsp"
        build.verified(path, arm)
        sidecar = path.with_suffix(".json")
        pairs[arm] = p.load(sidecar) | {"sha256": p.sha(sidecar.read_bytes())}
    identity = {
        "workers": {
            f"games-{a}": build.PAIR["digest"](programs[f"games-{a}"]) for a in p.ARMS
        },
        "probes": {
            a: build.PAIR["digest"](programs[f"probe-{a}"]) for a in results.PROBES
        },
        "pairs": pairs,
        "toolchain": p.load(work / "toolchain.json"),
    }
    check_build(identity)
    return programs, identity


def freeze(keys, work):
    names = (
        "binaries.json",
        "commitments.json",
        "source.sha256",
        "reveals.json",
        "records.sha256",
        "attempt.json",
    )
    unused([keys, *(p.HERE / name for name in names)])
    _, identity = inventory(work)
    values = {k: secrets.token_hex(32) for k in p.PANELS}
    p.derive(values)
    p.dump(keys, values)
    keys.chmod(0o600)
    p.dump(p.HERE / "binaries.json", identity)
    p.dump(p.HERE / "commitments.json", p.commitment(values))
    with (p.HERE / "source.sha256").open("xb") as stream:
        stream.write(p.sources())


def execute(program, name, request, rows, origin, folder):
    begin = time.monotonic_ns() - origin
    raw, elapsed = p.worker([program], request, timeout=600)
    end = time.monotonic_ns() - origin
    with (folder / f"{name}.txt.gz").open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0))
    rows.append(
        {
            "name": name,
            "start_ns": begin,
            "end_ns": end,
            "worker_ns": elapsed,
            "request": p.sha(request),
            "output": p.sha(raw),
        }
    )
    return raw


def attempt(runtime):
    return {
        "started": runtime["started"],
        "commitment": runtime["commitment"],
        "source": runtime["source"],
        "binaries": p.sha((p.HERE / "binaries.json").read_bytes()),
    }


def failed(folder, runtime, name, exc):
    detail = {"name": name, "error": type(exc).__name__}
    message = str(exc)
    if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
        message = message.replace(str(exc.cmd), name)
    if isinstance(exc, subprocess.CalledProcessError):
        detail["returncode"] = exc.returncode
    if isinstance(exc, subprocess.TimeoutExpired):
        detail["timeout_s"] = exc.timeout
    if isinstance(exc, OSError):
        detail["errno"] = exc.errno
        message = exc.strerror or detail["error"]
    detail["message"] = (
        message if "/" not in message and "\\" not in message else "Local path omitted"
    )
    runtime["failure"] = detail
    p.dump(folder / "incomplete.json", runtime)
    for field, filename in (
        ("stdout", "partial.txt.gz"),
        ("stderr", "partial.stderr.txt.gz"),
    ):
        data = getattr(exc, field, None)
        if data:
            with (folder / filename).open("xb") as stream:
                stream.write(gzip.compress(data, mtime=0))


def collect(args):
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    p.require(args.record == bool(args.keys), "only initial capture uses private keys")
    if args.record:
        unused(
            [
                p.HERE / "attempt.json",
                p.HERE / "reveals.json",
                p.HERE / "records.sha256",
            ]
        )
    keys = p.load(args.keys or p.HERE / "reveals.json")
    groups = schedule(keys)
    programs, identity = inventory(args.work)
    matches = identity == p.load(p.HERE / "binaries.json")
    if args.record:
        p.require(matches, "registered builds changed")
    args.output.mkdir(mode=0o700, parents=True)
    runtime = {
        "source": p.sha(frozen),
        "commitment": p.commitment(keys),
        "build": identity,
        "mode": "registered" if args.record else "replay",
        "matches_registration": matches,
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "probes": [],
        "runs": [],
        "started": time.time_ns(),
    }
    if args.record:
        p.dump(p.HERE / "attempt.json", attempt(runtime))
    origin = time.monotonic_ns()
    name = "pre-check"
    try:
        runtime["board"] = p.board()
        transcript = None
        for arm in results.PROBES:
            name = f"probe-{arm}"
            raw = execute(
                programs[name], name, b"", runtime["probes"], origin, args.output
            )
            results.probe(raw)
            p.require(transcript is None or raw == transcript, "probe order dependence")
            transcript = raw
        reports = {}
        for (family, panel, arm), cells in groups.items():
            name = f"{family}-{panel}-{arm}"
            raw = execute(
                programs[f"{family}-{arm}"],
                name,
                p.requests(cells),
                runtime["runs"],
                origin,
                args.output,
            )
            for case, run in results.prior.parse(family, panel, cells, raw).items():
                saved = reports.setdefault((panel, case), run.digests)
                p.require(saved == run.digests, "changed report")
        name = "post-check"
        runtime["elapsed_ns"] = time.monotonic_ns() - origin
        runtime["finished"] = time.time_ns()
        p.checked(p.HERE / "source.sha256", frozen)
        p.require(
            p.board() == runtime["board"]
            and p.sources() == frozen
            and inventory(args.work)[1] == identity
            and p.load(args.keys or p.HERE / "reveals.json") == keys,
            "device, source, build or keys changed during capture",
        )
        import review

        review.session(
            args.output, groups, runtime, frozen, keys, not args.record, pending=True
        )
        manifest = args.output / "runtime.json"
        p.dump(manifest, runtime)
        p.require(p.load(manifest) == runtime, "runtime readback")
        if args.record:
            records = p.listing(args.output, args.output.iterdir())
            with (p.HERE / "records.sha256").open("xb") as stream:
                stream.write(records)
            p.checked(p.HERE / "records.sha256", records)
            p.dump(p.HERE / "reveals.json", keys)
    except BaseException as exc:
        runtime["elapsed_ns"] = time.monotonic_ns() - origin
        failed(args.output, runtime, name, exc)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    lock = cmd.add_parser("freeze")
    lock.add_argument("keys", type=Path)
    lock.add_argument("--work", type=Path, required=True)
    run = cmd.add_parser("run")
    run.add_argument("work", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--keys", type=Path)
    run.add_argument("--record", action="store_true")
    options = parser.parse_args()
    if options.cmd == "freeze":
        freeze(options.keys, options.work)
    else:
        collect(options)
