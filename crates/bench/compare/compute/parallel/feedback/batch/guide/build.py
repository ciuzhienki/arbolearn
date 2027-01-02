"""Build the same-stream comparison, or export the pre-guide training inputs."""
# usage: python3 -BS build.py DEST [--arm LINKER | --previous]

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

from posterior_revision import restore

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[7]
STUDIES = HERE.parents[1]
SUMS = {
    "base": "a7a3ea8e0fedf2d5839ece1baae0cf6a30cf8f68013ad555b3832d7548e0aeaf",
    "both": "c3e54d074eba719059c22f58b3a4634a1e0fec31f0e75c35c0d00b1ae4c61221",
}
FLAGS = ["--edition=2024", "-Dwarnings", "-O", "-Coverflow-checks=yes"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(out, arm):
    out.mkdir(parents=True)
    for path in sorted((ROOT / "src").rglob("*.rs")):
        if not path.is_file() or path.resolve() != path:
            raise ValueError("expected regular source")
        dest = out / path.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)
    restore(out, with_guide=arm == "both")
    receipt = out / "lib.sha256"
    entries = sorted((out / "src").rglob("*.rs"), key=lambda p: p.as_posix())
    receipt.write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in entries))
    if sha(receipt) != SUMS[arm]:
        raise ValueError("changed inventory")
    print(arm, len(entries), sha(receipt), flush=True)


def previous(out):
    export(out, "base")
    for source in (STUDIES, ROOT / "examples/posterior"):
        dest = out / source.relative_to(ROOT)
        shutil.copytree(
            source, dest, ignore=shutil.ignore_patterns("__pycache__", "guide")
        )


def build(out, arm_linker):
    flags = ["rustc", *FLAGS]
    if arm_linker:
        flags.extend(
            [
                "--target",
                "aarch64-unknown-linux-gnu",
                f"-Clinker={arm_linker.resolve()}",
                "-Clinker-flavor=gcc",
            ]
        )
    link = []
    out.mkdir()
    for name in SUMS:
        directory = out / name
        export(directory, name)
        lib = out / f"lib{name}.rlib"
        subprocess.run(
            [
                *flags,
                "--cfg",
                'feature="search"',
                "--crate-name",
                "arbolearn",
                "--crate-type",
                "rlib",
                f"-Cmetadata={name}",
                directory / "src/lib.rs",
                "-o",
                lib,
            ],
            check=True,
        )
        link.extend(["--extern", f"{name}={lib}"])
    subprocess.run([*flags, *link, HERE / "pair.rs", "-o", out / "pair"], check=True)
    print("pair", sha(out / "pair"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--arm", type=Path)
    mode.add_argument("--previous", action="store_true")
    args = cli.parse_args()
    if args.previous:
        previous(args.out.resolve())
    else:
        build(args.out.resolve(), args.arm)
