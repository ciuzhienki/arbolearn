"""Verify the complete measurement directories independently of the fit readers."""
# usage: python3 -BS receipts.py RAW

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(path.name)
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(root.name)
    files = []
    for item in root.rglob("*"):
        if item.is_symlink():
            raise ValueError(item.name)
        if not item.is_dir():
            files.append(item.relative_to(root).as_posix())
    if not files:
        raise ValueError(root.name)
    records = "".join(f"{sha(root / f)}  {f}\n" for f in sorted(files))
    return hashlib.sha256(records.encode()).hexdigest()


def inventory(root):
    for name in (
        "narrow-development",
        "slots-development",
        "slots-validation",
        "slots-a",
        "slots-b",
        "hw5/results",
        "count/results",
        "alternating",
        "projection-records",
        "intervention-records",
    ):
        print(f"{digest(root / name)}  {name}")


def check(root):
    import contextlib
    import io

    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        inventory(root)
    print(report.getvalue(), end="")
    if report.getvalue() != (HERE / "records.sha256").read_text():
        raise ValueError("different measurements")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    check(cli.parse_args().root)
