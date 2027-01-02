"""Build the private driver from the original evaluator and one child module."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "factor/packed.rs"
SOURCES = ("main.rs", "model.rs", "joint.rs", "tests.rs")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    names = (
        "../factor/packed.rs",
        *SOURCES,
        "protocol.md",
        "build.py",
        "run.py",
        "review.py",
        "test_review.py",
    )
    return {name: digest(HERE / name) for name in names}


def compiler():
    return subprocess.check_output(["rustc", "--version"], text=True).strip()


def binary_sources():
    return {
        name: digest(HERE / name)
        for name in ("../factor/packed.rs", *SOURCES, "build.py")
    }


def build(folder, test=False, lint=False):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    sources = binary_sources()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        original = SOURCE.read_bytes()
        (temp / "packed.rs").write_bytes(original + b"\npub mod joint;\n")
        (temp / "packed").mkdir()
        shutil.copyfile(HERE / "joint.rs", temp / "packed/joint.rs")
        for name in ("model.rs", "tests.rs"):
            shutil.copyfile(HERE / name, temp / name)
        (temp / "main.rs").write_bytes(
            (HERE / "main.rs").read_bytes() + b"\nmod packed;\n"
        )
        program = temp / "worker"
        driver = "clippy-driver" if lint else "rustc"
        command = [
            driver,
            "--edition=2024",
            "-O",
            "-Ccodegen-units=1",
            "-Cstrip=symbols",
            "-Dwarnings",
            "main.rs",
            "-o",
            str(program),
        ]
        if test:
            command.append("--test")
        if lint:
            command.append("--emit=metadata")
        subprocess.run(command, check=True, cwd=temp)
        if test and not lint:
            subprocess.run([program, "--test-threads=1"], check=True, cwd=temp)
        if not test and not lint:
            if sources != binary_sources():
                raise ValueError("source changed during compilation")
            info = {"sha256": digest(program), "rustc": compiler(), "sources": sources}
            program.replace(folder / "reuse")
            (folder / "build.json").write_text(json.dumps(info, sort_keys=True) + "\n")
        print("packed.rs", hashlib.sha256(original).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    args = parser.parse_args()
    build(args.folder, args.test, args.lint)
