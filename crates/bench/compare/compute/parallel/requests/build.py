"""Expose only the four model helpers needed to separate construction from solving."""

import argparse
import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def stage(parent):
    work = parent / "requests"
    work.mkdir()
    for source in HERE.glob("*.rs"):
        shutil.copyfile(source, work / source.name)
    for name in (
        "waves/bounds.rs",
        "segments/kernel.rs",
        "segments/layout.rs",
        "warp/algebra.rs",
        "warp/stage.rs",
        "warp/finish.rs",
        "neural/device_kernel.rs",
        "neural/model.rs",
    ):
        path = parent / name
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(HERE.parent / name, path)
    world = (HERE.parent / "waves/world.rs").read_text()
    for name in ("tag", "stations", "draw", "distance"):
        needle = f"\nfn {name}("
        if world.count(needle) != 1:
            raise ValueError(f"Unexpected model interface for {name}")
        world = world.replace(needle, f"\npub(crate) fn {name}(")
    (parent / "waves/world.rs").write_text(world)
    return work


def host(work, source, flags, test):
    library = source / "libarbolearn.rlib"
    base = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=/workspace",
        *flags,
    ]
    subprocess.run(
        [
            *base,
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            *(f'--cfg=feature="{f}"' for f in ("search", "rl", "learning")),
            ROOT / "src/lib.rs",
            "-o",
            library,
        ],
        check=True,
    )
    binary = work / ("tests" if test else "worker")
    subprocess.run(
        [
            *base,
            "--extern",
            f"arbolearn={library}",
            *(["--test"] if test else []),
            source / "worker.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    if test:
        subprocess.run([binary, "--test-threads=1"], check=True)


def build(args):
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        flags = [f"--remap-path-prefix={tmp}=/requests"]
        source = stage(Path(tmp))
        if args.avx2:
            triple = subprocess.check_output(["rustc", "-vV"], text=True)
            if "host: x86_64-" not in triple:
                raise ValueError("AVX2 requires an x86-64 host")
            flags.append("-Ctarget-feature=+avx2,+fma")
        if not args.cuda:
            host(work, source, flags, args.check)
            return
        spec = importlib.util.spec_from_file_location(
            "waves_build", HERE.parent / "waves/build.py"
        )
        waves = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(waves)
        waves.HERE = source
        libraries = waves.libraries
        waves.libraries = lambda *fields: [*libraries(*fields), *flags]
        waves.build(work, "worker", True, args.glibc)


if __name__ == "__main__":
    os.environ.update(MISE_OFFLINE="1", MISE_AUTO_INSTALL="false")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--cuda", action="store_true")
    cli.add_argument("--glibc", choices=["2.39"])
    cli.add_argument("--avx2", action="store_true")
    args = cli.parse_args()
    if args.glibc and not args.cuda:
        cli.error("Only the CUDA builder takes a glibc target")
    build(args)
