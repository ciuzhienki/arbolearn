"""Build one local worker and record its exact source dependencies."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(work, libs, check):
    work.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, CARGO_PKG_RUST_VERSION="1.91", CARGO_INCREMENTAL="0")
    if libs is None:
        env["CARGO_TARGET_DIR"] = str(work / "target")
        env["CARGO_ENCODED_RUSTFLAGS"] = f"--remap-path-prefix={Path.home()}=/build"
        subprocess.run(
            [
                "cargo",
                "build",
                "--offline",
                "--locked",
                "--lib",
                "--release",
                "-j1",
                "-p",
                "arbolearn",
                "-p",
                "arbolearn-envs",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        libs = work / "target/release"
    libs = libs.resolve()
    source = (HERE.parent / "src/tasks.rs").read_text()
    shared = work / "tasks.rs"
    shared.write_text(source[source.index("use super::") : source.index("impl Pool {")])
    env["TASKS"] = str(shared)
    out = work / ("unit" if check else "controls")
    dep = work / "worker.d"
    flags = [
        "--edition=2024",
        "-Dwarnings",
        "-O",
        "-Ccodegen-units=1",
        "-Cstrip=symbols",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={ROOT}=.",
        "-L",
        f"dependency={libs / 'deps'}",
        HERE / "main.rs",
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags.extend(["--extern", f"{name}={libs}/lib{name}.rlib"])
    if check:
        flags.append("--test")
        subprocess.run(
            ["clippy-driver", *flags, "--emit=metadata", "--out-dir", work],
            env=env,
            check=True,
        )
    subprocess.run(
        ["rustc", *flags, f"--emit=dep-info={dep},link", "-o", out],
        cwd=ROOT,
        env=env,
        check=True,
    )
    if check:
        subprocess.run([out, "--test-threads=1"], check=True)
        return
    paths = {HERE.parent / "src/tasks.rs"}
    for file in (dep, libs / "libarbolearn.d", libs / "libarbolearn_envs.d"):
        for word in file.read_text().splitlines()[0].split(": ", 1)[1].split():
            path = (ROOT / word).resolve()
            if path != shared:
                paths.add(path)
    (work / "rust.txt").write_text(
        "".join(f"{p.relative_to(ROOT).as_posix()}\n" for p in sorted(paths))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--libs", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    build(args.work.resolve(), args.libs, args.check)
