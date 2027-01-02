# usage: run.py --program FILE --workers N --panel PANEL --out FILE [--seeds FILE]
"""Collect a complete panel without inspecting intermediate outcomes."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from plan import ROOT, WIDTHS, digest, require, sources

PANELS = ("dev", "validation", "blind-a", "blind-b")
COUNTS = {"lake": 96, "cliff": 96, "contracts": 4096, "stock": 1024, "lake8": 32}


def jobs(seeds, panel):
    counts = (
        COUNTS
        if panel.startswith("blind-")
        else {task: 64 if panel == "dev" else 32 for task in WIDTHS if task != "lake8"}
    )
    for i in range(max(counts.values())):
        for task, n in counts.items():
            if i < n:
                key = f"benefit:{seeds[panel]}:{task}:{i}".encode()
                yield task, i, int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def registration(seeds):
    require(set(seeds) == set(PANELS) and len(set(seeds.values())) == 4, "seed keys")
    unique = {seed for panel in PANELS for _, _, seed in jobs(seeds, panel)}
    require(len(unique) == 11072, "duplicate seed")
    envs = ROOT / "crates" / "envs"
    return {
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {panel: digest(salt.encode()) for panel, salt in seeds.items()},
        "anchors": digest((HERE / "anchors.tsv").read_bytes()),
        "source": sources(
            [
                ROOT / "Cargo.toml",
                ROOT / "Cargo.lock",
                envs / "Cargo.toml",
                *(ROOT / "src").rglob("*.rs"),
                *(envs / "src").rglob("*.rs"),
                *(HERE.parent / "src").glob("*.rs"),
                *(HERE / "src").glob("*.rs"),
                HERE / "run.py",
                HERE / "compile.py",
                HERE.parent / "plan.py",
            ]
        ),
    }


def read_seeds(path, check=False):
    seeds = json.loads(path.read_text())
    expected = json.loads((HERE / "registration.json").read_text())
    actual = registration(seeds)
    for item in actual:
        if item != "source" or check:
            require(actual[item] == expected[item], f"changed {item}")
    return seeds


def worker(command, dest, part):
    payload = "".join(f"{task}\t{i}\t{seed}\n" for task, i, seed in part).encode()
    with dest.open("xb") as out:
        subprocess.run(command, check=True, input=payload, stdout=out)
    with dest.open("rb") as data:
        received = [line.split(b"\t")[1:4] for line in data if line.startswith(b"P\t")]
    require(
        received == [line.split(b"\t") for line in payload.splitlines()],
        "incomplete worker",
    )
    return dest


def collect(program, workers, panel, seeds, out):
    data = list(jobs(read_seeds(seeds, check=True), panel))
    require(1 <= workers <= 4, "use one through four workers")
    command = [program.resolve()]
    if panel != "dev":
        model = HERE / "coefficients.tsv"
        require(
            digest(model.read_bytes()) == (HERE / "fit.sha256").read_text().strip(),
            "changed model",
        )
        command.append(model)
    if panel.startswith("blind-"):
        for name, checksum in json.loads((HERE / "frozen.json").read_text()).items():
            require(digest((HERE / name).read_bytes()) == checksum, f"changed {name}")
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            jobs_done = [
                executor.submit(
                    worker,
                    command,
                    Path(work) / str(i),
                    data[i * len(data) // workers : (i + 1) * len(data) // workers],
                )
                for i in range(workers)
            ]
        parts = [job.result() for job in jobs_done]
        content = hashlib.sha256()
        with (
            out.open("xb") as archive,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=archive, compresslevel=5, mtime=0
            ) as sink,
        ):
            for part in parts:
                with part.open("rb") as source:
                    while block := source.read(1 << 20):
                        content.update(block)
                        sink.write(block)
        with gzip.open(out, "rb") as data_in:
            require(
                hashlib.file_digest(data_in, "sha256").digest() == content.digest(),
                "archive mismatch",
            )
    print(panel, len(data), "pools")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--out", type=Path, required=True)
    collect(**vars(parser.parse_args()))
