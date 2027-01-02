"""Build two CPU libraries and link the same Planner client in both orders."""

import argparse
import json
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OLD = runpy.run_path(str(BASE / "tracking/build.py"))
ROOT, IMAGE, DEVICE, digest = (
    OLD[key] for key in ("ROOT", "image", "DEVICE", "digest")
)
BEFORE = "d012524a079c976861a094b12aba8e4c5c1739371e2861ae8b1b34d814b69493"
AFTER = "761389b810b275723f2026fab038e3ba92026a3c53319274d7f6e962b8d1a6df"
PATCH = "ba6c34cda52ab30d12dc90ae921e31236e62c24c81537365a8ba030925e77111"
FEATURES = ('--cfg=feature="vector-tanh"',)
CORE = [f'--cfg=feature="{f}"' for f in ("rl", "learning", "search")]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stage(folder):
    source = folder / DEVICE
    patch = HERE / "menu.patch"
    check(IMAGE(ROOT) == BEFORE and digest(patch) == PATCH, "wrong baseline or patch")
    shutil.copytree(ROOT / DEVICE, source)
    subprocess.run(
        ["patch", "--fuzz=0", "--batch", "-p1"],
        input=patch.read_bytes(),
        check=True,
        cwd=folder,
        stdout=subprocess.PIPE,
    )
    check(IMAGE(folder) == AFTER, "wrong patched device image")
    return source


def client():
    return [digest(HERE / file) for file in ("worker.rs", "adapter.rs", "inputs.rs")]


def libraries_only(work):
    work.mkdir(parents=True)
    version = subprocess.check_output(["rustc", "-vV"], text=True)
    host = version.split("host: ")[1].splitlines()[0]
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], text=True).strip()
    flags = [
        "--edition=2024",
        f"--target={host}",
        "-Copt-level=3",
        "-Ccodegen-units=1",
        "-Cdebuginfo=0",
    ]
    paths = [(Path.home(), "/build"), (sysroot, "/rust"), (ROOT, "/workspace")]
    record = {
        "toolchain": version.splitlines(),
        "flags": flags,
        "features": [CORE, FEATURES],
        "images": [BEFORE, AFTER],
    }
    with tempfile.TemporaryDirectory(dir=work) as folder:
        temp = Path(folder)
        source = stage(temp)
        env = os.environ | {"TMPDIR": folder, "RAYON_NUM_THREADS": "1"}

        def compile_file(file, output, args, remap):
            maps = [f"--remap-path-prefix={a}={b}" for a, b in [*paths, *remap]]
            subprocess.run(
                ["rustc", *flags, *maps, *args, file, "-o", output], check=True, env=env
            )

        def library(name, base, args, remap):
            out = work / f"lib{name}.rlib"
            extra = ["--crate-type=rlib", f"--crate-name={name}", *args]
            compile_file(base / "lib.rs", out, extra, remap)
            return out

        core = library("arbolearn", ROOT / "src", CORE, [])
        deps = [f"-Ldependency={core.parent}", "--extern", f"arbolearn={core}"]
        device = [*deps, *FEATURES]
        original = library("device_control", ROOT / DEVICE, device, [])
        proposal = library(
            "arbolearn_device",
            source,
            device,
            [(source, "/workspace/crates/device/src")],
        )
        libraries = {"a": original, "b": proposal}
        record["core"] = digest(core)
        record["libraries"] = {k: digest(f) for k, f in libraries.items()}
        check(len(set(record["libraries"].values())) == 2, "identical artifacts")
        for order in ("ab", "ba"):
            args = [*deps, "-Dwarnings", "-Cstrip=symbols"]
            for name, role in zip(("left", "right"), order, strict=True):
                args.extend(["--extern", f"{name}={libraries[role]}"])
            (work / f"{order}.rsp").write_text("\n".join(args) + "\n")
        return record


def link(work, record):
    version = subprocess.check_output(["rustc", "-vV"], text=True)
    check(version.splitlines() == record["toolchain"], "toolchain changed")
    record["client"] = client()
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], text=True).strip()
    paths = [(Path.home(), "/build"), (sysroot, "/rust"), (ROOT, "/workspace")]
    flags = [*record["flags"], *[f"--remap-path-prefix={a}={b}" for a, b in paths]]
    with tempfile.TemporaryDirectory(dir=work) as folder:
        env = os.environ | {"TMPDIR": folder, "RAYON_NUM_THREADS": "1"}
        for order in ("ab", "ba"):
            args = (work / f"{order}.rsp").read_text().splitlines()
            refs = OLD["bindings"](args)
            check(digest(Path(refs["arbolearn"])) == record["core"], "changed core")
            for name, role in zip(("left", "right"), order, strict=True):
                check(
                    digest(Path(refs[name])) == record["libraries"][role],
                    "changed device library",
                )
            subprocess.run(
                ["rustc", *flags, *args, HERE / "worker.rs", "-o", work / order],
                check=True,
                env=env,
            )
            record[order] = digest(work / order)
        check(record["ab"] != record["ba"], "missing reversal")
        (work / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    args = cli.parse_args()
    directory = args.work.resolve()
    link(directory, libraries_only(directory))
