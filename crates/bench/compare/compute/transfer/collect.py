# usage: python3 -BS collect.py --records DIR
"""Rebuild the frozen Rust collector and repeat all training in a new directory."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PILOTS = (("develop", 6510000, 16), ("validate", 6520000, 128))


def verify(manifest, root=HERE):
    names = set()
    for line in (HERE / manifest).read_text().splitlines():
        digest, name = line.split("  ", 1)
        if (
            name in names
            or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"source mismatch in {name}")
        names.add(name)
    if not names:
        raise ValueError(f"empty {manifest}")
    return names


def panels(pilot=False):
    if pilot:
        return PILOTS
    verify("selection.sha256")
    protocol = (HERE / "protocol.md").read_text()
    rows = (HERE / "seeds.tsv").read_text().splitlines()
    runs = list(PILOTS)
    for expected, line in zip("ab", rows, strict=True):
        name, sample = line.split("\t")
        draw = bytes.fromhex(sample)
        digest = hashlib.sha256(draw).hexdigest()
        if (
            name != expected
            or len(draw) != 32
            or f"{name.upper()} uses `{digest}`" not in protocol
        ):
            raise ValueError("blind seed commitment")
        first = int.from_bytes(draw[:7], "big") * 256
        if any(first < start + n and start < first + 256 for _, start, n in runs):
            raise ValueError("overlapping histories")
        runs.append((name, first, 256))
    return runs


def build(directory):
    core = verify("core.sha256", ROOT)
    base = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    subprocess.run(
        base
        + [
            "--crate-type",
            "rlib",
            "--crate-name",
            "arbolearn",
            "--cfg",
            'feature="learning"',
            "--cfg",
            'feature="rl"',
            "--emit",
            "dep-info,link",
            "--out-dir",
            directory,
            "src/lib.rs",
        ],
        check=True,
        cwd=ROOT,
    )
    deps = (directory / "arbolearn.d").read_text().splitlines()[0].split(": ", 1)[1]
    if set(deps.split()) != core:
        raise ValueError("the Rust build used different core modules")
    worker = directory / "transfer"
    flags = [
        *base,
        "--extern",
        f"arbolearn={directory / 'libarbolearn.rlib'}",
        HERE / "worker.rs",
    ]
    subprocess.run([*flags, "--test", "-o", directory / "tests"], check=True)
    subprocess.run([directory / "tests", "--test-threads=1"], check=True)
    subprocess.run([*flags, "-o", worker], check=True)
    return worker


def gather(worker, records, panel):
    name, first, count = panel
    kind = "pilot" if panel in PILOTS else "blind"
    output = records / f"{name}.tsv.xz"
    with (
        lzma.open(output, "xb", preset=3) as stream,
        subprocess.Popen(
            [worker, kind, str(first), str(count)], stdout=subprocess.PIPE
        ) as job,
    ):
        with job.stdout as pipe:
            shutil.copyfileobj(pipe, stream)
        if job.wait():
            raise RuntimeError(f"collector failed on {name}")


def main():
    parser = argparse.ArgumentParser(usage="python3 -BS collect.py --records DIR")
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    verify("protocol.sha256")
    runs = panels()
    records = args.records.resolve()
    records.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory(dir=records.parent) as directory:
        worker = build(Path(directory))
        for panel in runs:
            gather(worker, records, panel)


if __name__ == "__main__":
    main()
