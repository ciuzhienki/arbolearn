"""Check both hardware receipts against the single retained output."""

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import HERE, ROOT, check


def verify(data):
    targets = ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"]
    with (HERE / "portable.tsv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    check([r["target"] for r in rows] == targets, "wrong CPU targets")
    digest = hashlib.sha256(data).hexdigest()
    for row in rows:
        check(int(row["lines"]) == data.count(b"\n") == 320, "packet count")
        check(
            int(row["bytes"]) == len(data) and row["sha256"] == digest,
            "hardware disagreement",
        )
    kinds = [tuple(map(int, x.split(maxsplit=2)[:2])) for x in data.splitlines()]
    check(kinds == [(i, j) for i in range(10) for j in range(32)], "packet order")


def main(args):
    if args.binary:
        verify(subprocess.check_output([args.binary.resolve()]))
    else:
        saved = (args.records / "portable.out").read_bytes()
        verify(saved)
        with TemporaryDirectory(prefix="arbolearn-portable-") as tmp:
            lib = Path(tmp) / "libarbolearn.rlib"
            binary = Path(tmp) / "tester"
            flags = [
                "rustc",
                "--edition=2024",
                "-Dwarnings",
                "-O",
                "-Coverflow-checks=yes",
                "-Cstrip=symbols",
            ]
            subprocess.run(
                [
                    *flags,
                    "--crate-name",
                    "arbolearn",
                    "--crate-type",
                    "rlib",
                    "src/lib.rs",
                    "-o",
                    lib,
                ],
                cwd=ROOT,
                check=True,
            )
            subprocess.run(
                [
                    *flags,
                    "--extern",
                    f"arbolearn={lib}",
                    HERE / "portable.rs",
                    "-o",
                    binary,
                ],
                cwd=ROOT,
                check=True,
            )
            check(subprocess.check_output([binary]) == saved, "local replay differs")
    print("Matched both CPU digests for 320 packets")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    group = cmd.add_mutually_exclusive_group(required=True)
    group.add_argument("--records", type=Path)
    group.add_argument("--binary", type=Path)
    main(cmd.parse_args())
