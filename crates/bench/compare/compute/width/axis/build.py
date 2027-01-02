"""Build the production search and a private Axis variant with no registry."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_lock():
    lock = json.loads((HERE / "freeze.json").read_bytes())
    for name, expected in lock["inputs"].items():
        if digest((HERE / name).read_bytes()) != expected:
            raise ValueError(f"registration mismatch in {name}")
    return lock


def sources():
    for row in (HERE / "source.sha256").read_text().splitlines():
        expected, name = row.split("  ")
        data = (ROOT / name).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"source mismatch in {name}")
        yield name, data


def build(out, work, target=None, linker=None):
    flags = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={work}=tree",
    ]
    if target:
        flags.extend(["--target", target])
    if linker:
        flags.extend([f"-Clinker={linker}", "-Clinker-flavor=gcc"])

    for name, data in sources():
        if name.startswith("src/"):
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    externs = []
    for role in ("base", "axis"):
        if role == "axis":
            subprocess.run(
                ["git", "apply", "--whitespace=error", "-"],
                input=(HERE / "candidate.patch").read_bytes(),
                cwd=work,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(work.parent)},
                check=True,
            )
            if "noise_others" not in (work / "src/search.rs").read_text():
                raise ValueError("patch did not apply")
        lib = work / f"libarbolearn-{role}.rlib"
        subprocess.run(
            [
                *flags,
                "--crate-type=rlib",
                "--crate-name=arbolearn",
                "--cfg",
                'feature="search"',
                f"-Cmetadata={role}",
                "src/lib.rs",
                "-o",
                lib,
            ],
            cwd=work,
            check=True,
        )
        link = ["--extern", f"arbolearn={lib}"]
        adapter = work / f"lib{role}.rlib"
        subprocess.run(
            [
                *flags,
                "--crate-type=rlib",
                f"--crate-name={role}",
                *link,
                HERE / "games.rs",
                "-o",
                adapter,
            ],
            check=True,
        )
        externs.extend(["--extern", f"{role}={adapter}"])
        if not target:
            example = work / f"example-{role}"
            subprocess.run(
                [*flags, *link, HERE / "examples.rs", "--cfg", role, "-o", example],
                check=True,
            )
            subprocess.run([example], check=True)
    subprocess.run(
        [
            *flags,
            *externs,
            "-L",
            f"dependency={work}",
            HERE / "collector.rs",
            "-o",
            out,
        ],
        check=True,
    )
    print(digest(out.read_bytes()), out.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target")
    parser.add_argument("--linker", type=Path)
    args = parser.parse_args()
    check_lock()
    output = args.output.resolve()
    if output.exists():
        parser.error("output already exists")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        build(output, Path(folder), args.target, args.linker and args.linker.resolve())
