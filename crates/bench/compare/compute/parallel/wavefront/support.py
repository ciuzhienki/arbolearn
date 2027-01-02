"""Compare the shortcut to the full normalized policy on generated finite payoffs."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from stage import POINT


def check(tree):
    import hashlib

    paths = sorted(
        p.relative_to(tree) for p in tree.rglob("*") if p.is_file() and p.name != "demo"
    )
    text = "".join(
        f"{hashlib.sha256((tree / p).read_bytes()).hexdigest()}  {p}\n"
        for p in sorted(paths, key=str)
    )
    if hashlib.sha256(text.encode()).hexdigest() != POINT:
        raise ValueError("use the staged point source tree")
    with tempfile.TemporaryDirectory(dir=tree.parent) as work:
        temp = Path(work)
        src = temp / "device"
        shutil.copytree(tree / "crates/device/src", src)
        with (src / "kernel/revalue.rs").open("a") as output:
            output.write("\n" + Path(__file__).with_suffix(".rs").read_text())
        with (src / "lib.rs").open("a") as output:
            output.write("\nfn main() { kernel::revalue::check_support(); }\n")
        flags = [
            "rustc",
            "--edition=2024",
            "-Coverflow-checks=yes",
            "-Copt-level=1",
            "-Ccodegen-units=3",
        ]
        features = [
            arg
            for name in ("rl", "search", "learning")
            for arg in ("--cfg", f'feature="{name}"')
        ]
        subprocess.run(
            [
                *flags,
                "--crate-name=arbolearn",
                "--crate-type=rlib",
                *features,
                tree / "src/lib.rs",
            ],
            check=True,
            cwd=temp,
        )
        subprocess.run(
            [
                *flags,
                "--extern",
                "arbolearn=libarbolearn.rlib",
                src / "lib.rs",
                "-o",
                "support",
            ],
            check=True,
            cwd=temp,
        )
        subprocess.run([temp / "support"], check=True, cwd=temp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    check(parser.parse_args().point.resolve())
