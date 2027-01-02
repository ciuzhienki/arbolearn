"""Collect the seven intermediate laws in an isolated copy of the Rust workspace."""

import argparse
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[12]
PANELS = (2000, 2200)
LAWS = (0.88, 0.86, 0.85, 0.84, 0.83, 0.82, 0.80)
REFIT = Path("examples/generalization/refit.rs")
OLD = b"const LAWS: [f64; 7] = [1., 0.99, 0.97, 0.95, 0.9, 0.7, 1. / 3.];\n"
PATCHED = "a61734bd609116b474aaa0ffa9cf229a1e833568877a74ce0e617cef1008274c"
TEST = "control::metered::risk::shift::correspondence::refit::tail::escape::collect"


def replace_laws(original):
    values = ", ".join(f"{p:.2f}" for p in LAWS)
    new = f"const LAWS: [f64; 7] = [{values}];\n".encode()
    updated = original.replace(OLD, new)
    if original.count(OLD) != 1 or hashlib.sha256(updated).hexdigest() != PATCHED:
        raise ValueError("unexpected collector source")
    return updated


def verify(root):
    for line in (HERE.parents[1] / "collector.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source mismatch in {name}")


def copy_workspace(work):
    if work.resolve().is_relative_to(ROOT):
        raise ValueError("temporary copy must be outside the source tree")
    paths = [Path("Cargo.lock")]
    for package in ("", "bench", "crates/envs", "crates/validation"):
        paths.append(Path(package) / "Cargo.toml")
        for name in ("src", "examples"):
            for item in (ROOT / package / name).rglob("*.rs"):
                paths.append(item.relative_to(ROOT))
    # The example embeds seven CSV files for its earlier replay tests.
    folder = Path("docs/performance/generalization")
    for pattern in (
        "development.csv",
        "held-out.csv",
        "alpha.csv",
        "replication/panel-*.csv",
    ):
        paths.extend(p.relative_to(ROOT) for p in (ROOT / folder).glob(pattern))
    for path in paths:
        target = work / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    verify(work)
    target = work / REFIT
    target.write_bytes(replace_laws(target.read_bytes()))


def build(work, jobs):
    copy_workspace(work)
    command = [
        "cargo",
        "test",
        "--locked",
        "--offline",
        "--release",
        "--example",
        "generalization",
        "--no-run",
        "--message-format=json",
        "--jobs",
        str(jobs),
        "--target-dir",
        str(work / "target"),
    ]
    artifacts = subprocess.check_output(command, cwd=work)
    return next(
        Path(row["executable"])
        for row in map(json.loads, artifacts.splitlines())
        if row.get("executable") and row["target"]["name"] == "generalization"
    )


def collect(binary, output, jobs):
    def one(h):
        cmd = [binary, "--exact", TEST, "--ignored", "--nocapture", "--test-threads=1"]
        raw = subprocess.check_output(
            cmd, cwd=binary.parent, env=dict(os.environ, ARBOLEARN_HISTORY=str(h))
        )
        lines = [s for s in raw.splitlines() if s.startswith(b"escape,")]
        pilots = [s for s in lines if s.startswith(b"escape,pilot,")]
        if len(pilots) != len(LAWS) or any(
            not s.startswith(f"escape,pilot,{h},{law},".encode())
            for law, s in enumerate(pilots)
        ):
            raise ValueError(f"incomplete history {h}")
        return b"\n".join(lines) + b"\n"

    output.mkdir()
    for panel in PANELS:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(one, range(panel, panel + 96)))
        with lzma.open(output / f"panel-{panel}.csv.xz", "xb", preset=3) as archive:
            archive.writelines(rows)
        print(f"Completed panel {panel}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="a new directory outside the source tree"
    )
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        parser.error("choose a new directory outside the source tree")
    verify(ROOT)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        binary = build(work, args.jobs)
        collect(binary, output, args.jobs)
    verify(ROOT)


if __name__ == "__main__":
    main()
