"""Bind each panel to distinct random streams and explicit source inputs."""

import gzip
import json
import secrets
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
sys.path.insert(0, str(WIDTH / "schedule"))

import design
from design import ROOT, as_json, digest, emit, records, require

TASKS = ("9", "hex")
SIZES = {"dev": 768, "validation": 768, "a": 2560, "b": 2560}
BLIND = ("a", "b")
META = (
    "registration.json",
    "source.sha256",
    "seeds.json",
    "selected.tsv",
    "frozen.json",
)
FILES = (*META, *(f"{p}.tsv.gz" for p in SIZES))
INPUTS = (
    "audit.py",
    "inference.py",
    "measure.py",
    "oracle.py",
    "plan.py",
    "benefit/evidence.py",
    "benefit/run.py",
    "endgame/allocation.py",
    "endgame/oracle.rs",
    "endgame/records.py",
    "endgame/registration.py",
    "endgame/review.py",
    "endgame/seeds.json",
    "schedule/design.py",
    "schedule/hex_check.rs",
    "schedule/review.py",
    "schedule/seeds.json",
    "proofs/build.py",
    "proofs/frozen.py",
    "proofs/protocol.md",
    "proofs/review.py",
    "proofs/test_proofs.py",
)


def blocks(panel, salt):
    for task in reversed(TASKS) if panel == "b" else TASKS:
        for number in range(SIZES[panel]):
            key = f"proofs:{salt}:{task}:{number}"
            labels = sorted("0123", key=lambda i: digest(f"{key}:arm:{i}".encode()))
            jobs = []
            for slot in range(8):
                streams = tuple(
                    int(digest(f"{key}:{slot}:{j}".encode())[:16], 16) for j in range(3)
                )
                order = "".join(labels[(i + slot) % 4] for i in (0, 1, 3, 2))
                jobs.append((task, *streams, order))
            yield task, number, key, jobs


def streams(salts):
    require(
        set(salts) == set(SIZES) and len(set(salts.values())) == len(SIZES),
        "panel salts",
    )
    old = json.loads((records.HERE / "seeds.json").read_text())
    seen = {
        seed
        for p, layout in records.PANELS.items()
        for job, rank in records.jobs(old[p], layout, (0, 0))
        for seed in (*job[1:4], rank)
    }
    prior = json.loads((design.HERE / "seeds.json").read_text())
    seen.update(
        s for *_, jobs in design.blocks(prior) for job in jobs for s in job[1:4]
    )
    for panel, salt in salts.items():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "salt")
        for *_, jobs in blocks(panel, salt):
            for job in jobs:
                for s in job[1:4]:
                    require(s not in seen and s > 10_000_000, "stream collision")
                    seen.add(s)


def hashes(base, names):
    return "".join(f"{digest((base / n).read_bytes())}  {n}\n" for n in sorted(names))


def register(path, work=None, seeds=None):
    create = work is not None
    signature = path / "registration.json"
    inventory = path / "source.sha256"
    if create:
        path.mkdir(parents=True, exist_ok=True)
        salt_map = (
            json.loads(seeds.read_text())
            if seeds
            else {p: secrets.token_hex(32) for p in SIZES}
        )
        binary = digest((work / "proofs").read_bytes())
        names = (work / "rust.txt").read_text().splitlines()
        names.extend(
            [
                "Cargo.toml",
                "Cargo.lock",
                "crates/bench/Cargo.toml",
                "crates/envs/Cargo.toml",
                "crates/validation/Cargo.toml",
                *((WIDTH / n).relative_to(ROOT).as_posix() for n in INPUTS),
            ]
        )
    else:
        require({p.name for p in path.iterdir()} == set(FILES), "record inventory")
        require(
            all((path / p).is_file() and not (path / p).is_symlink() for p in FILES),
            "file type",
        )
        salt_map = json.loads((path / "seeds.json").read_text())
        binary = json.loads(signature.read_text())["worker"]
        names = [line.split("  ", 1)[1] for line in inventory.read_text().splitlines()]
    require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    require(
        len(set(names)) == len(names)
        and all(
            not Path(n).is_absolute()
            and (ROOT / n).resolve().is_relative_to(ROOT)
            and (ROOT / n).is_file()
            for n in names
        ),
        "source inventory",
    )
    streams(salt_map)
    source = hashes(ROOT, names)
    data = {
        "source": digest(source.encode()),
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "worker": binary,
        "salts": {p: digest(s.encode()) for p, s in salt_map.items()},
    }
    emit(inventory, source, create)
    emit(signature, as_json(data), create)
    emit(path / "seeds.json", as_json(salt_map), create)
    return salt_map


def collect(path, work, panel, salt):
    payload = "".join(
        "\t".join(map(str, row)) + "\n"
        for *_, jobs in blocks(panel, salt)
        for row in jobs
    )
    require(
        digest((work / "proofs").read_bytes())
        == json.loads((path / "registration.json").read_text())["worker"],
        "worker changed",
    )
    result = subprocess.check_output([work / "proofs"], input=payload.encode())
    with (path / f"{panel}.tsv.gz").open("xb") as out:
        out.write(gzip.compress(result, compresslevel=3, mtime=0))
