"""Commit the workload and library roles, then run each group in a separate process."""

import argparse
import gzip
import json
import platform
import secrets
import time
from itertools import product
from pathlib import Path

import build
import panels as p

RESPONSES = {"ab": "paired", "ba": "reverse", "aa": "identical", "bb": "both"}
CACHED = {"ab": "paired", "ba": "reversed", "aa": "identical", "bb": "both"}
LIBRARIES = ("arbolearn", "arbolearn_device", "device_variant")


def digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and bytes.fromhex(value).hex() == value
    )


def sidecar(pair):
    # Recover the exact field order used by the library builders.
    data = {
        "images": pair["images"],
        "cuda": pair["cuda"],
        "libraries": {key: pair["libraries"][key] for key in LIBRARIES},
        "arguments": pair["arguments"],
    }
    return (json.dumps(data, indent=2) + "\n").encode("ascii")


def check_build(identity):
    p.require(set(identity) == {"workers", "pairs"}, "build fields")
    workers, pairs = identity["workers"], identity["pairs"]
    names = {f"{f}-{a}" for f, a in product(p.FAMILIES, p.ARMS)}
    p.require(
        set(workers) == names
        and all(digest(x) for x in workers.values())
        and len(set(workers.values())) == len(names),
        "worker identities",
    )
    p.require(set(pairs) == set(p.ARMS), "library pairs")
    sources = dict(zip("ab", build.PAIR["IMAGES"], strict=True))
    identities = {}
    for arm, pair in pairs.items():
        libs = pair["libraries"]
        p.require(
            set(pair) == {"images", "cuda", "libraries", "arguments", "sha256"}
            and pair["cuda"] is True
            and pair["images"] == [sources[k] for k in arm]
            and set(libs) == set(LIBRARIES)
            and all(digest(x) for x in (*libs.values(), pair["arguments"]))
            and pair["sha256"] == p.sha(sidecar(pair)),
            "library metadata",
        )
        for lib, label in zip(LIBRARIES, "-" + arm, strict=True):
            fixed = identities.setdefault((lib, label), libs[lib])
            p.require(fixed == libs[lib], "crossed library mismatch")
    p.require(len(set(identities.values())) == 5, "distinct libraries")
    p.require(len({r["arguments"] for r in pairs.values()}) == 4, "response identities")


def inventory(work):
    cached = not (work / "ab" / "worker").exists()
    workers, pairs = {}, {}
    for arm in p.ARMS:
        directory = work / (CACHED[arm] if cached else arm)
        workers[f"games-{arm}"] = directory / "worker"
        workers[f"holes-{arm}"] = work / f"holes-{arm}" / "worker"
        folder = work / "clean" if cached and arm in ("ab", "aa") else directory
        response = folder / f"{RESPONSES[arm]}.rsp"
        lines = build.verified(response, arm.upper())
        files = build.PAIR["bindings"](lines)
        p.require(
            Path(files["arbolearn_device"]).name == "libdevice_control.rlib"
            and Path(files["device_variant"]).name == "libarbolearn_device.rlib",
            "physical crate order",
        )
        path = response.with_suffix(".json")
        pairs[arm] = p.load(path) | {"sha256": p.sha(path.read_bytes())}
    identity = {
        "workers": {k: p.sha(v.read_bytes()) for k, v in workers.items()},
        "pairs": pairs,
    }
    check_build(identity)
    return workers, identity


def unused(names):
    for path in names:
        p.require(
            not path.exists() and not path.is_symlink(), f"already exists: {path.name}"
        )


def freeze(keys, work):
    unused(
        [
            keys,
            *(
                p.HERE / f
                for f in (
                    "binaries.json",
                    "commitments.json",
                    "source.sha256",
                    "reveals.json",
                    "records.sha256",
                )
            ),
        ]
    )
    _, identity = inventory(work)
    values = {k: secrets.token_hex(32) for k in p.PANELS}
    p.derive(values)
    p.dump(keys, values)
    keys.chmod(0o600)
    p.dump(p.HERE / "binaries.json", identity)
    p.dump(p.HERE / "commitments.json", p.commitment(values))
    with (p.HERE / "source.sha256").open("xb") as stream:
        stream.write(p.sources())


def schedule(keys):
    groups = p.cells(keys)
    p.require(
        set(groups) == set(product(p.FAMILIES, p.PANELS, p.ARMS)), "incomplete schedule"
    )
    return groups


def collect(args):
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    p.require(args.record == bool(args.keys), "only initial capture uses private keys")
    if args.record:
        unused([p.HERE / "reveals.json", p.HERE / "records.sha256"])
    keys = p.load(args.keys or p.HERE / "reveals.json")
    groups = schedule(keys)
    workers, identity = inventory(args.work)
    if args.record:
        p.require(
            identity == p.load(p.HERE / "binaries.json"), "registered builds changed"
        )
    args.output.mkdir(parents=True)
    runtime = {
        "source": p.sha(frozen),
        "commitment": p.commitment(keys),
        "build": identity,
        "board": p.board(),
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "runs": [],
        "started": time.time_ns(),
    }
    origin = time.monotonic_ns()
    for (family, panel, arm), cells in groups.items():
        name = f"{family}-{panel}-{arm}"
        request = p.requests(cells)
        program = workers[f"{family}-{arm}"]
        begin = time.monotonic_ns() - origin
        raw, elapsed = p.worker([program], request, timeout=600)
        end = time.monotonic_ns() - origin
        with (args.output / f"{name}.txt.gz").open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0))
        runtime["runs"].append(
            {
                "name": name,
                "start_ns": begin,
                "end_ns": end,
                "worker_ns": elapsed,
                "request": p.sha(request),
                "output": p.sha(raw),
            }
        )
    runtime["elapsed_ns"] = time.monotonic_ns() - origin
    runtime["finished"] = time.time_ns()
    p.require(
        p.board() == runtime["board"]
        and p.sources() == frozen
        and inventory(args.work)[1] == identity,
        "device, source or build changed during capture",
    )
    p.dump(args.output / "runtime.json", runtime)
    if args.record:
        p.dump(p.HERE / "reveals.json", keys)
        with (p.HERE / "records.sha256").open("xb") as stream:
            stream.write(p.listing(args.output, args.output.iterdir()))


def main():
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
    args = parser.parse_args()
    if args.cmd == "freeze":
        freeze(args.keys, args.work)
    else:
        collect(args)


if __name__ == "__main__":
    main()
