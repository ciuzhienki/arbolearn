"""Build the experiment against an isolated copy of the production posterior."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
FLAGS = ["--edition=2024", "-Dwarnings", "-O", "-Coverflow-checks=yes"]
MODULES = ("gradient", "fixtures")


def stage(out, modules=MODULES):
    out.mkdir(parents=True)
    inputs = []
    for path in sorted((ROOT / "src").rglob("*.rs")):
        dest = out / path.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)
        inputs.append(path)
    folder = out / "src/root/_posterior"
    with folder.with_suffix(".rs").open("a") as file:
        for name in modules:
            path = HERE / f"{name}.rs"
            inputs.append(path)
            shutil.copyfile(path, folder / path.name)
            print(f"mod {name};", file=file)
    dest = folder / "gradient"
    dest.mkdir()
    inputs.append(HERE / "linear.rs")
    shutil.copyfile(inputs[-1], dest / "linear.rs")
    return inputs


def build(out, linker=None, modules=MODULES, main=None, worker="check"):
    inputs = stage(out, modules)
    if main is None:
        main = out / "main.rs"
        main.write_text("fn main() { arbolearn::root::Posterior::check_study(); }\n")
    else:
        inputs.append(main)
    inputs.append(Path(__file__).resolve())
    inventory = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
        for p in sorted(inputs)
    )
    (out / "inputs.sha256").write_text(inventory)
    print("inputs", hashlib.sha256(inventory.encode()).hexdigest(), flush=True)
    flags = ["rustc", *FLAGS]
    if linker is not None:
        flags.extend(
            [
                "--target",
                "aarch64-unknown-linux-gnu",
                f"-Clinker={linker.resolve()}",
                "-Clinker-flavor=gcc",
            ]
        )
    lib = out / "libarbolearn.rlib"
    subprocess.run(
        [
            *flags,
            "--cfg",
            'feature="search"',
            "--crate-name",
            "arbolearn",
            "--crate-type",
            "rlib",
            out / "src/lib.rs",
            "-o",
            lib,
        ],
        check=True,
    )
    subprocess.run(
        [*flags, main, "--extern", f"arbolearn={lib}", "-o", out / worker], check=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--arm", type=Path)
    opt = cli.parse_args()
    build(opt.out, opt.arm)
