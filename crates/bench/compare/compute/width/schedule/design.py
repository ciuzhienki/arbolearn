"""Commit fresh streams and reproduce the balanced rows exactly."""

import argparse
import json
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
sys.path[:0] = [str(WIDTH / "endgame"), str(WIDTH)]

import records
from plan import ROOT, digest, require, sources
from registration import as_json, emit

SIZES = {"9": 2560, "10": 2560, "hex": 1024}
PANELS = ("a", "b")
METHODS = ("native", "short", "long", "trim")
PAIRS = (("long", "native"), ("trim", "short"), ("trim", "native"))
FAMILY = len(PAIRS) * len(SIZES) * 2


def order(permutation, slot):
    return "".join(permutation[(k + slot) % 8] for k in (0, 1, 7, 2, 6, 3, 5, 4))


def blocks(salts):
    for panel in PANELS:
        for task in SIZES if panel == "a" else reversed(SIZES):
            for index in range(SIZES[task]):
                key = f"schedule:{salts[panel]}:{task}:{index}"
                labels = sorted(
                    "01234567", key=lambda i: digest(f"{key}:arm:{i}".encode())
                )
                rows = []
                for slot in range(8):
                    streams = tuple(
                        int(digest(f"{key}:{slot}:{j}".encode())[:16], 16)
                        for j in range(3)
                    )
                    rows.append((task, *streams, order(labels, slot)))
                yield panel, task, index, rows


def signature(salts, binary):
    require(set(salts) == set(PANELS) and len(set(salts.values())) == 2, "panel salts")
    for x in (*salts.values(), binary):
        require(len(x) == 64 and bytes.fromhex(x).hex() == x, "digest")
    old = json.loads((records.HERE / "seeds.json").read_text())
    seen = {
        seed
        for p, layout in records.PANELS.items()
        for job, rank in records.jobs(old[p], layout, (0, 0))
        for seed in (*job[1:4], rank)
    }
    for *_, rows in blocks(salts):
        for row in rows:
            for seed in row[1:4]:
                require(
                    seed not in seen and not 7011029 <= seed <= 7015124,
                    "duplicate seed",
                )
                seen.add(seed)
    board = ROOT / "crates/bench/compare/src"
    return {
        "source": sources(
            [
                ROOT / "Cargo.toml",
                ROOT / "Cargo.lock",
                *(ROOT / "src").rglob("*.rs"),
                board / "othello.rs",
                *(board / "othello").glob("*.rs"),
                *(
                    WIDTH / f"{m}.py"
                    for m in (
                        "plan",
                        "audit",
                        "oracle",
                        "measure",
                        "inference",
                        "benefit/run",
                        "benefit/evidence",
                    )
                ),
                *(
                    records.HERE / f
                    for f in (
                        "endgame.rs",
                        "oracle.rs",
                        "seeds.json",
                        "records.py",
                        "registration.py",
                        "allocation.py",
                        "review.py",
                    )
                ),
                *HERE.glob("*.rs"),
                *HERE.glob("*.py"),
            ]
        ),
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "binary": binary,
        "seed_sha256": {k: digest(x.encode()) for k, x in salts.items()},
    }


def check(path):
    salts = json.loads((path / "seeds.json").read_text())
    registered = path / "registration.json"
    emit(
        registered,
        as_json(signature(salts, json.loads(registered.read_text())["binary"])),
        False,
    )
    return salts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--register", type=Path, metavar="WORKER")
    parser.add_argument("--seeds", type=Path)
    a = parser.parse_args()
    if a.register:
        salts = (
            json.loads(a.seeds.read_text())
            if a.seeds
            else {k: secrets.token_hex(32) for k in PANELS}
        )
        certificate = signature(salts, digest(a.register.read_bytes()))
        a.records.mkdir(parents=True, exist_ok=True)
        emit(a.records / "registration.json", as_json(certificate), True)
        emit(a.records / "seeds.json", as_json(salts), True)
    else:
        require(not a.seeds, "use registered seeds")
        for *_, rows in blocks(check(a.records)):
            for row in rows:
                print(*row, sep="\t")


if __name__ == "__main__":
    main()
