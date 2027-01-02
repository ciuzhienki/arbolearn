"""Verify each native outcome against the independent grid interpreter."""

import gzip
import json
from datetime import datetime
from hashlib import sha256
from typing import NamedTuple

from build import rust_inputs
from oracle import reconstruct, start
from record import (
    HERE,
    PASSES,
    check_permit,
    encode,
    inspect_lock,
    jobs,
    listing,
    require,
    salt_bytes,
    sha,
)

ROOT = HERE.parents[5]


def sources():
    return listing(
        ROOT,
        [
            HERE / "protocol.md",
            HERE / "commitments.json",
            ROOT / "Cargo.toml",
            ROOT / "Cargo.lock",
            ROOT / "crates/envs/Cargo.toml",
            *HERE.glob("*.rs"),
            *HERE.glob("*.py"),
            *ROOT.glob("src/**/*.rs"),
            *ROOT.glob("crates/envs/src/**/*.rs"),
        ],
    )


def frozen():
    seal, lock = inspect_lock()
    source = sources()
    require(
        lock["source"] == sha(source)
        and source == (HERE / "source.sha256").read_bytes()
        and lock["protocol"] == sha((HERE / "protocol.md").read_bytes()),
        "source change",
    )
    rust = rust_inputs()
    require(set(lock["workers"]) == {"x86_64", "aarch64"}, "worker coverage")
    for arch, digest in lock["workers"].items():
        receipt = lock["build"][arch]
        require(
            receipt["inputs"] == rust
            and receipt["worker"] == digest
            and receipt["rustc"]
            and len(receipt["commands"]) == 3
            and all("-Copt-level=3" in argv for argv in receipt["commands"])
            and (
                ("--target=aarch64-unknown-linux-gnu" in receipt["commands"][-1])
                == (arch == "aarch64")
            ),
            "build receipt",
        )
    return seal, lock


class Panel(NamedTuple):
    meta: dict
    actors: list
    sizes: list
    train_ns: int
    walks: int
    runs: dict
    digest: str


def read(records, stage, key, selection, seal, workers, repeat=None):
    header = records / f"{stage}.json"
    body = records / f"{stage}.jsonl.gz"
    require(
        all(p.is_file() and not p.is_symlink() for p in (header, body)),
        "missing " + stage + " archive",
    )
    meta = json.loads(header.read_bytes())
    require(
        encode(meta) == header.read_bytes()
        and meta["stage"] == stage
        and meta["freeze"] == seal
        and meta["selection"] == selection
        and meta["sha256"] == sha(body.read_bytes())
        and meta["worker"] == (repeat or workers[meta["arch"]])
        and datetime.fromisoformat(meta["finished"])
        >= datetime.fromisoformat(meta["started"])
        and all(
            type(meta[k]) is int and meta[k] > 0
            for k in ("cpu_ns", "elapsed_ns", "worker_ns", "peak_kib")
        ),
        "collector metadata",
    )
    if not repeat:
        ticket = meta["permit"]
        check_permit(ticket, stage, meta["arch"], seal, selection, meta["worker"])
        require(
            datetime.fromisoformat(ticket["issued"])
            <= datetime.fromisoformat(meta["started"]),
            "unissued permit",
        )
    else:
        require(meta["permit"] is None, "repeat has a measurement permit")
    salt = salt_bytes(stage, key)
    digest = sha256()
    runs = {}
    walks = steps = 0
    with gzip.open(body, "rb") as f:
        for line, (label, cmd) in zip(f, jobs(stage, salt), strict=True):
            _, _, row = json.loads(line)
            require(encode((label, cmd, row)) == line, "job stream")
            if not cmd:
                cliff, lake, steps, train_ns, sizes = row
                require(
                    len(cliff) == 48
                    and len(lake) == 16
                    and set(cliff + lake) <= set(range(4))
                    and steps == 210_000
                    and train_ns > 0
                    and len(sizes) == 4
                    and min(sizes) > 0,
                    "frozen controllers",
                )
                actors = [cliff, lake]
                deterministic = [actors, steps]
            elif cmd[0] == 0:
                expected = start(0, *cmd[1:3]) + start(1, *cmd[3:5])
                require(row == expected, "root snapshot")
                cells = row[::2]
                walks += row[1] + row[3]
                deterministic = row
            else:
                _, task, budget, seed, _ = cmd
                rebuilt = reconstruct(task, cells[task], actors[task], budget, seed)
                require(
                    encode(rebuilt) == encode(row[:-1]),
                    f"transitions, evidence, schedule or stream at {label}",
                )
                times = row[-1]
                require(
                    len(times) == PASSES - 1
                    and all(
                        len(p) == 3 and all(type(t) is int and t > 0 for t in p)
                        for p in times
                    ),
                    "timing shape",
                )
                steps += PASSES * sum(sum(x) for x in rebuilt[0])
                runs[label[1:]] = row
                deterministic = rebuilt
            digest.update(encode((label, cmd, deterministic)))
    require(meta["steps"] == steps + walks, "total calls")
    return Panel(meta, actors, sizes, train_ns, walks, runs, digest.hexdigest())
