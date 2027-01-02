"""Source and data bindings shared by the resident service collector and reader."""

import hashlib
import json
import sys
from pathlib import Path

import order

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))
from waves import monitor, workload

require = workload.require
files = ("final.f32", "development.txt", "labels.tsv")
MODEL, BOARDS, LABELS = files


def compact(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def write(path, data):
    with path.open("xb") as output:
        output.write(data)


def save(path, obj):
    write(path, compact(obj))


def read(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    require(compact(value) == raw, f"noncanonical JSON in {path.name}")
    return value


def sha(path):
    require(
        path.is_file() and not path.is_symlink(), f"missing regular file {path.name}"
    )
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def listing(root, paths):
    return "".join(
        f"{sha(path)}  {path.relative_to(root).as_posix()}\n"
        for path in sorted(set(paths))
    ).encode()


def inventory(folder):
    paths = list(folder.rglob("*"))
    require(not any(p.is_symlink() for p in paths), "link in archive")
    return listing(folder, [p for p in paths if p.is_file()])


def sources():
    own = [
        *HERE.glob("*.py"),
        *HERE.glob("*.rs"),
        HERE / "commitments.json",
        HERE / "initial.sha256",
        HERE / "attempt.json",
        HERE / "failed.json",
        HERE / "amendment.md",
        HERE / "schema.md",
        HERE / "protocol.md",
    ]
    paths = [
        "Cargo.toml",
        "Cargo.lock",
        "crates/device/Cargo.toml",
        "crates/burn/Cargo.toml",
        "crates/burn/Cargo.lock",
        "crates/bench/measurements/compute.sha256",
        "crates/bench/compare/python/panel_check.py",
        "crates/bench/compare/python/trials.py",
        "crates/bench/compare/compute/parallel/endplay/build.py",
        "crates/bench/compare/compute/parallel/endplay/records.sha256",
        "crates/bench/compare/compute/parallel/waves/build.py",
        "crates/bench/compare/compute/parallel/waves/monitor.py",
        "crates/bench/compare/compute/parallel/waves/workload.py",
        "crates/burn/examples/othello.rs",
    ]
    for folder in ("crates/burn/examples/othello", "crates/bench/compare/src/othello"):
        own.extend((ROOT / folder).rglob("*.rs"))
    return listing(ROOT, [*own, *(ROOT / p for p in paths)])


def library():
    common = (ROOT / "crates/bench/measurements/compute.sha256").read_text()
    selected = {ROOT / line.split("  ", 1)[1] for line in common.splitlines()}
    for path in selected:
        require(path.is_relative_to(ROOT) and path == path.resolve(), "library path")
    for folder in ("src", "crates/device/src", "crates/burn/src"):
        require(set((ROOT / folder).rglob("*.rs")) <= selected, "missing library input")
    return order.digest(listing(ROOT, selected))


def bindings():
    raw = (HERE.parent / "endplay/records.sha256").read_text()
    by_file = {line[66:]: line[:64] for line in raw.splitlines()}
    return {
        MODEL: by_file["input/final.f32"],
        BOARDS: by_file["input/development.txt"],
        LABELS: by_file["dev-b/labels/transcript.tsv"],
    }


def inputs(folder):
    require(
        {name: sha(folder / name) for name in files} == bindings(),
        "endplay input changed",
    )
    boards = [
        tuple(map(int, row.split()))
        for row in (folder / BOARDS).read_bytes().splitlines()
    ]
    require(len(boards) == order.LIMIT, "panel length")
    labels = [{} for _ in boards]
    for line in (folder / LABELS).read_text().splitlines():
        if line.startswith("L\t"):
            _, _, position, action, score = line.split()
            slot = int(position) + order.BASE
            move, value = int(action), int(score)
            require(
                order.BASE <= slot < order.LIMIT
                and 0 <= move < 64
                and value in (-1, 0, 1)
                and move not in labels[slot],
                "invalid or duplicate label",
            )
            labels[slot][move] = value
    for i in range(order.BASE, order.LIMIT):
        own, opp, player, passes = boards[i]
        require(
            (own | opp).bit_count() == 50
            and not own & opp
            and player in (0, 1)
            and passes in (0, 1)
            and len(set(labels[i].values())) >= 2,
            "invalid panel position",
        )
    return boards, labels


def build_sources():
    paths = [
        *HERE.glob("*.rs"),
        HERE / "build.py",
        HERE.parent / "endplay/build.py",
        HERE.parent / "waves/build.py",
        ROOT / "crates/burn/Cargo.lock",
        ROOT / "Cargo.toml",
        ROOT / "crates/burn/Cargo.toml",
        ROOT / "crates/device/Cargo.toml",
    ]
    for folder in ("crates/burn/examples/othello", "crates/bench/compare/src/othello"):
        paths.extend((ROOT / folder).rglob("*.rs"))
    return order.digest(listing(ROOT, paths))


def identity(worker):
    receipt = read(worker.parent / "receipt.json")
    require(
        receipt["sources"] == build_sources()
        and receipt["worker"] == sha(worker)
        and receipt["library"] == library(),
        "stale resident worker",
    )
    return {"board": monitor.board(), **receipt}


def verify(keys):
    frozen = read(HERE / "commitments.json")
    require(frozen["keys"] == order.committed(keys), "wrong schedule keys")
    require(frozen["inputs"] == bindings(), "wrong training inputs")
    require(frozen["library"] == library(), "library differs")
    workload.checked(HERE / "source.sha256", sources())
    return frozen
