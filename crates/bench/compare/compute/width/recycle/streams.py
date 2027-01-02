"""Generate paired jobs and bind the four panels to the compiled inputs."""

import gzip
import json
import secrets
import subprocess

from build import HERE, ROOT, WIDTH
from proofs import frozen as previous
from proofs.frozen import as_json, digest, emit, records, require

BLIND = ("a", "b")
PANELS = {"dev": 768, "validation": 768, "a": 2560, "b": 2560}
MAIN = ("5", "hex")
META = (
    "registration.json",
    "source.sha256",
    "seeds.json",
    "selected.tsv",
    "frozen.json",
)
FILES = (*META, "clocks.tsv", *(f"{k}.tsv.gz" for k in PANELS))
hashes = previous.hashes


def coin(line):
    return int(digest(f"recycle:mix:{line}".encode())[:16], 16)


def blocks(panel, salt):
    sizes = dict.fromkeys(MAIN, PANELS[panel])
    if panel in BLIND:
        sizes["9"] = 256
    for task in reversed(sizes) if panel == "b" else sizes:
        for index in range(sizes[task]):
            key = f"recycle:{salt}:{task}:{index}"
            perm = sorted("0123", key=lambda i: digest(f"{key}:order:{i}".encode()))
            jobs = []
            for slot in range(8):
                seeds = tuple(
                    int(digest(f"{key}:{slot}:{j}".encode())[:16], 16) for j in range(3)
                )
                order = "".join(perm[(i + slot) % 4] for i in (0, 1, 3, 2))
                jobs.append((task, *seeds, order))
            yield task, index, jobs


def distinct(salts):
    require(
        set(salts) == set(PANELS) and len(set(salts.values())) == len(PANELS),
        "panel salts",
    )
    old = json.loads((records.HERE / "seeds.json").read_text())
    seen = {
        s
        for p, layout in records.PANELS.items()
        for job, rank in records.jobs(old[p], layout, (0, 0))
        for s in (*job[1:4], rank)
    }
    old = json.loads((previous.design.HERE / "seeds.json").read_text())
    seen.update(
        s for *_, jobs in previous.design.blocks(old) for row in jobs for s in row[1:4]
    )
    old = json.loads((previous.HERE / "seeds.json").read_text())
    for p, salt in old.items():
        seen.update(
            s for *_, jobs in previous.blocks(p, salt) for row in jobs for s in row[1:4]
        )
    for p, salt in salts.items():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "salt")
        for *_, jobs in blocks(p, salt):
            for row in jobs:
                for s in (*row[1:4], coin(row[1])):
                    require(s >= 2**32 and s not in seen, "duplicate stream")
                    seen.add(s)


def inputs(work):
    paths = (work / "rust.txt").read_text().splitlines()
    paths.extend(
        [
            "Cargo.toml",
            "Cargo.lock",
            "crates/bench/Cargo.toml",
            "crates/envs/Cargo.toml",
            "crates/validation/Cargo.toml",
        ]
    )
    earlier = [
        n
        for n in previous.INPUTS
        if not n.startswith("proofs/") and n != "schedule/review.py"
    ]
    earlier.extend(["proofs/build.py", "proofs/frozen.py", "proofs/seeds.json"])
    paths.extend((WIDTH / n).relative_to(ROOT).as_posix() for n in earlier)
    paths.extend(
        (HERE / n).relative_to(ROOT).as_posix()
        for n in (
            "protocol.md",
            "build.py",
            "streams.py",
            "policy.py",
            "review.py",
            "test_recycle.py",
        )
    )
    return paths


def register(path, work=None, seeds=None):
    create = bool(work)
    signature = path / "registration.json"
    inventory = path / "source.sha256"
    if create:
        path.mkdir(parents=True, exist_ok=True)
        require(not any(path.iterdir()), "nonempty records directory")
        salts = (
            json.loads(seeds.read_text())
            if seeds
            else {p: secrets.token_hex(32) for p in PANELS}
        )
        binary = digest((work / "recycle").read_bytes())
        names = inputs(work)
    else:
        require({p.name for p in path.iterdir()} == set(FILES), "record inventory")
        require(
            all((path / p).is_file() and not (path / p).is_symlink() for p in FILES),
            "record type",
        )
        salts = json.loads((path / "seeds.json").read_text())
        binary = json.loads(signature.read_text())["worker"]
        names = [line.split("  ", 1)[1] for line in inventory.read_text().splitlines()]
    require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    require(
        len(set(names)) == len(names)
        and all((ROOT / n).resolve().is_relative_to(ROOT) for n in names),
        "source list",
    )
    distinct(salts)
    source = hashes(ROOT, names)
    info = {
        "worker": binary,
        "source": digest(source.encode()),
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "salts": {p: digest(s.encode()) for p, s in salts.items()},
    }
    emit(inventory, source, create)
    emit(signature, as_json(info), create)
    emit(path / "seeds.json", as_json(salts), create)
    return salts


def collect(path, work, panel, salt):
    payload = "".join(
        "\t".join(map(str, job)) + "\n"
        for *_, jobs in blocks(panel, salt)
        for job in jobs
    )
    worker = work / "recycle"
    require(
        digest(worker.read_bytes())
        == json.loads((path / "registration.json").read_text())["worker"],
        "changed worker",
    )
    result = subprocess.check_output([worker], input=payload.encode())
    with (path / f"{panel}.tsv.gz").open("xb") as f:
        f.write(gzip.compress(result, compresslevel=3, mtime=0))
