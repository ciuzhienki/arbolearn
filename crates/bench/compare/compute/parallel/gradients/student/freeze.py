"""Bind a fresh fit before collecting the test games, in a new private copy only."""

import argparse
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def line(path):
    return f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n"


def freeze(records, build, output):
    # Replaced files belong exclusively to this new run. Keep the committed
    # protocol, commitments, training programs and holdout reader byte-for-byte.
    changes = {"models.sha256", "rust.sha256", "selection.tsv"}
    original = (HERE / "holdout.sha256").read_text().splitlines(keepends=True)
    for record in original:
        _, name = record.rstrip().split("  ")
        if record != line(HERE / name):
            raise ValueError(f"changed holdout input {name}")
    output.mkdir(parents=True)
    dest = output / "gradients/student"
    for folder in ("boards", "drawset", "costfloor", "gradients", "gradients/student"):
        source = ROOT / folder
        target = output / folder
        target.mkdir()
        for p in source.iterdir():
            if source == HERE and p.name in changes | {"holdout.sha256"}:
                continue
            if p.suffix in {".py", ".rs", ".sha256", ".txt", ".tsv", ".md"}:
                shutil.copyfile(p, target / p.name)
    shutil.copyfile(build / "rust.sha256", dest / "rust.sha256")
    (dest / "models.sha256").write_text(line(records / "student/models.jsonl.gz"))
    subprocess.run(
        [
            sys.executable,
            "-BS",
            dest / "selection.py",
            "--records",
            records,
            "--output",
            dest / "selection.tsv",
        ],
        check=True,
    )
    with (dest / "holdout.sha256").open("x") as f:
        for record in original:
            _, name = record.rstrip().split("  ")
            f.write(line(dest / name) if name in changes else record)
    print(line(dest / "holdout.sha256"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "build", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    freeze(**vars(cli.parse_args()))
