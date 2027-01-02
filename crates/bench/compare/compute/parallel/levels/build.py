"""Build a CPU checker and optionally link the worker to prepared CUDA dependencies."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKED = HERE.parent / "factor" / "packed.rs"
FILES = ("worker", "image", "simulate", "view", "kernel", "device", "tests")


def stage(work):
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a new build directory")
    src = work / "src"
    src.mkdir()
    inputs = {}
    for path in [PACKED, *(HERE / f"{stem}.rs" for stem in FILES), HERE / "build.py"]:
        data = path.read_bytes()
        inputs[path.name] = hashlib.sha256(data).hexdigest()
        if path == PACKED:
            data += b'\ninclude!("view.rs");\n'
        if path.suffix == ".rs":
            (src / path.name).write_bytes(data)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--deps", type=Path, help="local rustc response file for CUDA")
    args = parser.parse_args()
    work = args.work.resolve()
    inputs = stage(work)
    flags = [
        "rustc",
        "--edition=2024",
        "-Dwarnings",
        "-O",
        "-Ccodegen-units=1",
        "-Cstrip=symbols",
        f"--remap-path-prefix={work}=levels",
        str(work / "src" / "worker.rs"),
    ]
    env = dict(os.environ, TMPDIR=str(work))
    tests = work / "tests"
    subprocess.run([*flags, "--test", "-o", tests], env=env, check=True)
    subprocess.run([tests, "--test-threads=1"], env=env, check=True)
    if args.deps:
        inputs["response"] = hashlib.sha256(args.deps.read_bytes()).hexdigest()
        flags.extend(["--cfg=level_gpu", f"@{args.deps.resolve()}"])
    executable = work / "levels"
    subprocess.run([*flags, "-o", executable], env=env, check=True)
    metadata = {
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).splitlines(),
        "inputs": inputs,
        "worker": hashlib.sha256(executable.read_bytes()).hexdigest(),
    }
    (work / "build.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
