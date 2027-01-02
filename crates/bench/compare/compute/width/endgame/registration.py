"""Commit the inputs before development and freeze widths before transfer."""

import json
import platform
import secrets
import subprocess
from pathlib import Path

from plan import ROOT, digest, require, sources
from records import HERE, PANELS, WIDTH, jobs


def as_json(data):
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def signature(salts, binaries):
    require(
        set(salts) == set(PANELS) and len(set(salts.values())) == 4,
        "duplicate panel salts",
    )
    require(set(binaries) == {"endgame", "oracle"}, "binary names")
    for text in (*salts.values(), *binaries.values()):
        require(
            len(text) == 64 and bytes.fromhex(text).hex() == text,
            "invalid digest or salt",
        )
    seen = set()
    for key, layout in PANELS.items():
        for job, rank in jobs(salts[key], layout, (0, 0)):
            for seed in (*job[1:4], rank):
                require(seed not in seen, "duplicate stream")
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
                *HERE.glob("*.rs"),
                *HERE.glob("*.py"),
            ]
        ),
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "binary": binaries,
        "seed_sha256": {key: digest(s.encode()) for key, s in salts.items()},
    }


def emit(path, text, create):
    if create:
        with path.open("x", encoding="ascii") as stream:
            stream.write(text)
    else:
        require(path.read_bytes() == text.encode(), f"mismatch in {path.name}")


def fingerprints(work):
    return {key: digest((work / key).read_bytes()) for key in ("endgame", "oracle")}


def register(records, work, seeds):
    salts = (
        json.loads(seeds.read_text())
        if seeds
        else {key: secrets.token_hex(32) for key in PANELS}
    )
    data = signature(salts, fingerprints(work))
    records.mkdir(parents=True, exist_ok=True)
    emit(records / "registration.json", as_json(data), True)
    emit(records / "seeds.json", as_json(salts), True)


def read(records, work):
    salts = json.loads((records / "seeds.json").read_text())
    path = records / "registration.json"
    binaries = fingerprints(work) if work else json.loads(path.read_text())["binary"]
    emit(path, as_json(signature(salts, binaries)), False)
    return salts


def freeze(records, text, create):
    emit(records / "selected.tsv", text, create)
    names = ("registration.json", "selected.tsv", "dev.tsv.gz", "validation.tsv.gz")
    data = {name: digest((records / name).read_bytes()) for name in names}
    emit(records / "frozen.json", as_json(data), create)


def environment(workers):
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next(
            (
                row.split(":", 1)[1].strip()
                for row in cpuinfo.read_text().splitlines()
                if row.startswith("model name")
            ),
            cpu,
        )
    return as_json(
        {
            "architecture": platform.machine(),
            "processor": cpu,
            "workers": workers,
            "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
            "python": platform.python_version(),
        }
    )
