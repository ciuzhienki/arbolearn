# usage: python3 -BS collect.py --records NEW_DIR [--stage tune|blind|all]
"""Build the four-round game and collect histories into a fresh directory."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from model import HERE, require

ROOT = HERE.parents[5]
PRELIM = (("develop", 19100000, 32), ("validate", 19200000, 128))


def check(file, root):
    names = set()
    for line in (HERE / file).read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        require(
            name not in names
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            f"changed input {name}",
        )
        names.add(name)
    require(names, f"empty inventory {file}")
    return names


def ranges(text, protocol):
    runs = list(PRELIM)
    for name, line in zip("ab", text.splitlines(), strict=True):
        k, hexadecimal = line.split("\t")
        draw = bytes.fromhex(hexadecimal)
        digest = hashlib.sha256(draw).hexdigest()
        require(
            k == name
            and len(draw) == 32
            and f"{name.upper()} uses `{digest}`" in protocol,
            "commitment",
        )
        first = int.from_bytes(draw[:6], "big") * 65536
        require(
            first >= 20_000_000
            and all(first + 384 <= s or s + n <= first for _, s, n in runs),
            "seed overlap",
        )
        runs.append((k, first, 384))
    return tuple(runs)


def panels():
    return ranges((HERE / "seeds.tsv").read_text(), (HERE / "protocol.md").read_text())


def build(tmp):
    flags = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    subprocess.run(
        [
            *flags,
            "--crate-name",
            "arbolearn",
            "--crate-type",
            "rlib",
            "--cfg",
            'feature="search"',
            "--out-dir",
            tmp,
            "src/lib.rs",
        ],
        cwd=ROOT,
        check=True,
    )
    command = [
        *flags,
        "--extern",
        f"arbolearn={tmp / 'libarbolearn.rlib'}",
        HERE / "study.rs",
    ]
    subprocess.run([*command, "--test", "-o", tmp / "test"], check=True)
    subprocess.run([tmp / "test", "--test-threads=1"], check=True)
    subprocess.run([*command, "-o", tmp / "study"], check=True)
    subprocess.run(
        [sys.executable, "-BS", HERE / "test_review.py", "--worker", tmp / "study"],
        check=True,
    )
    return tmp / "study"


def gather(worker, records, runs):
    for name, first, n in runs:
        command = [worker, str(first), str(n)]
        if name in ("a", "b"):
            command.append("blind")
        with (
            lzma.open(records / f"{name}.tsv.xz", "xb", preset=3) as out,
            subprocess.Popen(command, stdout=subprocess.PIPE) as proc,
        ):
            with proc.stdout as stream:
                shutil.copyfileobj(stream, out)
            require(proc.wait() == 0, "collection failed")


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS collect.py --records NEW_DIR [--stage tune|blind|all]"
    )
    parser.add_argument("--stage", choices=("tune", "blind", "all"), default="all")
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    check("source.sha256", ROOT)
    runs = PRELIM
    if args.stage != "tune":
        check("selection.sha256", HERE)
        runs = panels()
        if args.stage == "blind":
            runs = runs[2:]
    records = args.records.resolve()
    records.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=records.parent) as tmp:
        worker = build(Path(tmp))
        gather(worker, records, runs)


if __name__ == "__main__":
    main()
