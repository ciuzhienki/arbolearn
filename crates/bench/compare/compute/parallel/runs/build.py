"""Build a paired Linux CPU benchmark from either side of the measured patch."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from capture import ARCH, build_ids, encode, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
DEVICE = Path("crates/device/src")
ENVS = Path("crates/envs/src")
CORE = Path("src")
PATCH = ROOT / "crates/bench/measurements/runs.patch"
CHANGE = "ebd86adfdf59a11f5d1eb1dfd6b785f0867e32be658015bf98d7ff444d84f6d5"
A = "83f8f9a5c6c3b7c3b82076e756b1ee5650972c8057d9c191ed5b58d8c8eda3be"
B = "6f8557981f7759cf849f39131449c51f0fe4019538c9acb28a92aa66605ad345"
FLAGS = [
    "--edition=2024",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Cdebuginfo=0",
    "-Dwarnings",
]
FEATURES = [f'--cfg=feature="{f}"' for f in ("learning", "search", "rl")]


def image(device_root):
    members = {
        file.relative_to(root).as_posix(): sha(file.read_bytes())
        for root, base in ((ROOT, CORE), (ROOT, ENVS), (device_root, DEVICE))
        for file in (root / base).rglob("*.rs")
    }
    return sha("".join(f"{h}  {p}\n" for p, h in sorted(members.items())).encode())


def pair(directory):
    data = PATCH.read_bytes()
    current = image(ROOT)
    require(sha(data) == CHANGE and current in (A, B), "different source or patch")
    shutil.copytree(ROOT / DEVICE, directory / DEVICE)
    reverse = current == B
    subprocess.run(
        ["patch", "--fuzz=0", "--batch", "-p1", "-R" if reverse else "-N"],
        input=data,
        cwd=directory,
        check=True,
    )
    roots = (directory, ROOT) if reverse else (ROOT, directory)
    require(tuple(map(image, roots)) == (A, B), "source fingerprint")
    return tuple(root / DEVICE for root in roots)


def build(output, arch, linker):
    version = subprocess.check_output(["rustc", "-vV"], text=True)
    host = version.split("host: ")[1].splitlines()[0]
    target = f"{arch}-unknown-linux-gnu"
    flags = FLAGS + [
        f"--remap-path-prefix={ROOT}=/workspace",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    if host != target:
        require(linker is not None, "supply a cross C compiler driver")
        flags += [f"--target={target}", f"-Clinker={linker}", "-Clinker-flavor=gcc"]
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=output) as stage:
        tmp = Path(stage)
        a, b = pair(tmp)

        def compile_file(path, name, extra):
            result = tmp / f"lib{name}.rlib"
            subprocess.run(
                [
                    "rustc",
                    *flags,
                    "--crate-type=rlib",
                    "--crate-name",
                    name,
                    *extra,
                    path / "lib.rs",
                    "-o",
                    result,
                ],
                check=True,
            )
            return result

        core = compile_file(ROOT / CORE, "arbolearn", FEATURES)
        deps = ["--extern", f"arbolearn={core}"]
        env = compile_file(ROOT / ENVS, "arbolearn_envs", deps)
        device = [*deps, '--cfg=feature="vector-tanh"']
        left = compile_file(a, "arbolearn_device", device)
        right = compile_file(b, "candidate", device)
        for name, x, y in (("ab", left, right), ("ba", right, left)):
            subprocess.run(
                [
                    "rustc",
                    *flags,
                    f"-Ldependency={tmp}",
                    *deps,
                    "--extern",
                    f"arbolearn_envs={env}",
                    "--extern",
                    f"left={x}",
                    "--extern",
                    f"right={y}",
                    HERE / "worker.rs",
                    "-o",
                    output / name,
                ],
                check=True,
            )
    report = {"compiler": version.splitlines(), "binaries": build_ids(output)}
    require(len(set(report["binaries"].values())) == 2, "build order")
    (output / "build.json").write_bytes(encode(report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--arch", choices=ARCH, default=os.uname().machine)
    cli.add_argument("--linker", help="cross C compiler driver")
    opt = cli.parse_args()
    build(opt.work.resolve(), opt.arch, opt.linker)
