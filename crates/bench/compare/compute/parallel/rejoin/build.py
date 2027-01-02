"""Build native or AArch64 workers with the library and its grid environments."""
# usage: build.py --work DIR [--check | --arm] [--prepare]

import argparse
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def rust_inputs():
    digest = sha256(Path(__file__).read_bytes())
    for base in (ROOT / "src", ROOT / "crates/envs/src", HERE):
        for path in sorted(base.rglob("*.rs")):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build(work, arm=False, check=False, prepare=False):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    flags = [
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    if arm:
        flags.append("--target=aarch64-unknown-linux-gnu")
    environment = {**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"}
    args = [*flags, "-L", f"dependency={work}"]
    source = rust_inputs()
    compiler = subprocess.check_output(["rustc", "-Vv"])
    commands = []
    digest = sha256(Path(__file__).read_bytes())
    digest.update(compiler)
    digest.update(str(flags).encode())
    for crate, src in (("arbolearn", "src"), ("arbolearn_envs", "crates/envs/src")):
        lib = work / f"lib{crate}.rlib"
        options = [f"--crate-name={crate}", "--crate-type=rlib"]
        if crate == "arbolearn":
            for feature in ("search", "rl", "learning"):
                options.extend(["--cfg", f'feature="{feature}"'])
        for path in sorted((ROOT / src).rglob("*.rs")):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(sha256(path.read_bytes()).digest())
        cache = lib.with_suffix(".digest")
        commands.append(["rustc", *args, *options, f"{src}/lib.rs", "-o", lib])
        if (
            not lib.is_file()
            or not cache.is_file()
            or cache.read_bytes() != digest.digest() + sha256(lib.read_bytes()).digest()
        ):
            subprocess.run(
                commands[-1],
                cwd=ROOT,
                env=environment,
                check=True,
            )
            cache.write_bytes(digest.digest() + sha256(lib.read_bytes()).digest())
        args.extend(["--extern", f"{crate}={lib}"])
    if prepare:
        return
    args += ["--crate-name=rejoin", HERE / "main.rs"]
    if check:
        tests = [*args, "--test"]
        subprocess.run(
            ["clippy-driver", *tests, "--emit=metadata", "--out-dir", work], check=True
        )
        subprocess.run(["rustc", *tests, "-o", work / "unit"], check=True)
        subprocess.run([work / "unit", "--test-threads=1"], check=True)
    if arm:
        linker = work / "arm-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        environment.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
        args += [f"-Clinker={linker}", "-Clinker-flavor=gcc"]
    commands.append(["rustc", *args, "-o", work / "worker"])
    subprocess.run(commands[-1], env=environment, check=True)
    if source != rust_inputs():
        raise RuntimeError("inputs changed during build")

    def normalize(arg):
        return (
            str(arg)
            .replace(str(work), "$BUILD")
            .replace(str(ROOT), "$ROOT")
            .replace(str(Path.home()), "$HOME")
        )

    receipt = {
        "inputs": source,
        "rustc": compiler.decode().splitlines(),
        "zig": subprocess.check_output(["zig", "version"], text=True).strip()
        if arm
        else None,
        "commands": [list(map(normalize, cmd)) for cmd in commands],
        "rust_version": environment["CARGO_PKG_RUST_VERSION"],
        "libraries": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(work.glob("*.rlib"))
        },
        "worker": sha256((work / "worker").read_bytes()).hexdigest(),
    }
    (work / "build.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--arm", action="store_true")
    cli.add_argument("--prepare", action="store_true")
    build(**vars(cli.parse_args()))
