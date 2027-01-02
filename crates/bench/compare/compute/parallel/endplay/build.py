"""Build the endgame study using a private search patch and optional Burn kernels."""

import argparse
import json
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BURN = ROOT / "crates/burn"


def network(work, cuda):
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(work / "target"))
    features = "cpu-fast"
    if cuda:
        host = next(
            line.split()[1]
            for line in subprocess.check_output(
                ["rustc", "-vV"], text=True
            ).splitlines()
            if line.startswith("host:")
        )
        runpy.run_path(str(HERE.parent / "waves/build.py"))["configure_cuda"](env, host)
        features += ",cuda-fast,resident"
    command = [
        "cargo",
        "build",
        "--manifest-path",
        BURN / "Cargo.toml",
        "--release",
        "--locked",
        "--offline",
        "--features",
        features,
        "--example",
        "othello",
        "--message-format=json-render-diagnostics",
    ]
    messages = subprocess.check_output(command, cwd=ROOT, env=env)
    (work / "build.jsonl").write_bytes(messages)
    deps, native, libraries = {}, {}, {}
    for row in map(json.loads, messages.splitlines()):
        if row["reason"] == "build-script-executed":
            native.update(dict.fromkeys(row["linked_paths"]))
        if row["reason"] == "compiler-artifact":
            for path in map(Path, row["filenames"]):
                if path.suffix in {".rlib", ".so", ".dylib", ".dll"}:
                    deps[path.parent] = None
                if path.suffix == ".rlib":
                    libraries[row["target"]["name"]] = path
    args = [f"-Ldependency={path}" for path in deps]
    args.extend(f"-L{path}" for path in native)
    args += ["--extern", f"arbolearn_burn={libraries['arbolearn_burn']}"]
    args += ["--cfg", 'feature="network"']
    if cuda:
        args += ["--cfg", 'feature="cuda"']
    return args


def build(work, mode, check=False):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    flags = [
        "--edition=2024",
        "-Copt-level=3",
        "-Ccodegen-units=16",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    load = runpy.run_path(str(HERE.parent / "segments/build.py"))["load"]
    redraw = load("redraw")
    redraw.panel = load("prediction")
    lib = work / "libarbolearn.rlib"
    with tempfile.TemporaryDirectory(dir=work) as folder:
        tree = Path(folder)
        redraw.instrument(tree, ROOT)
        subprocess.run(
            [
                "rustc",
                *flags,
                f"--remap-path-prefix={tree}=model",
                "--crate-name=arbolearn",
                "--crate-type=rlib",
                "--cfg",
                'feature="search"',
                "src/lib.rs",
                "-o",
                lib,
            ],
            cwd=tree,
            env={**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"},
            check=True,
        )
    args = [*flags, "--extern", f"arbolearn={lib}", "--crate-name=endplay"]
    if mode != "fixture":
        args += network(work, mode == "cuda")
    args.append(HERE / "worker.rs")
    if check:
        test = [*args, "--test"]
        subprocess.run(
            ["clippy-driver", *test, "--emit=metadata", "--out-dir", work], check=True
        )
        subprocess.run(["rustc", *test, "-o", work / "unit"], check=True)
        subprocess.run([work / "unit", "--test-threads=1"], check=True)
    subprocess.run(["rustc", *args, "-o", work / "worker"], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--mode", choices=("fixture", "cpu", "cuda"), default="fixture")
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    build(options.work, options.mode, options.check)
