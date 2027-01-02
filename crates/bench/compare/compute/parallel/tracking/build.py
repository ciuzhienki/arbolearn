# usage: python3 -BS build.py --work DIR [--source ROOT] [--cuda] [--control-pair] [--paired-rsp FILE]
"""Build a paired worker. Only the explicit CUDA option needs a CUDA toolchain."""

import argparse
import hashlib
import itertools
import json
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
DEVICE = Path("crates/device/src")
IMAGES = (
    "d012524a079c976861a094b12aba8e4c5c1739371e2861ae8b1b34d814b69493",
    "6ebc48a6caa42eaf93d92dac10fa119869b8a770c8fe463e16b5c648e8e79318",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image(base):
    files = sorted((base / DEVICE).rglob("*.rs"))
    text = "".join(f"{digest(p)}  {p.relative_to(base).as_posix()}\n" for p in files)
    return hashlib.sha256(text.encode()).hexdigest()


def sources(root, temp):
    # Accept either frozen tree. Never patch the checkout or a shared cache.
    current = image(root)
    if current not in IMAGES:
        raise ValueError(
            "Unknown device source. Pass --source with the restored study snapshot."
        )
    index = IMAGES.index(current)
    folders = [temp / "original", temp / "changed"]
    for base in folders:
        shutil.copytree(root / DEVICE, base / DEVICE)
    command = ["git", "apply", "--no-index"]
    if index:
        command.append("--reverse")
    env = os.environ | {"GIT_CEILING_DIRECTORIES": str(temp)}
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    subprocess.run(
        [*command, HERE / "mask.patch"], cwd=folders[1 - index], env=env, check=True
    )
    if tuple(map(image, folders)) != IMAGES:
        raise ValueError("The paired source images do not match the frozen hashes.")
    return [f / DEVICE for f in folders]


def adapters(temp):
    for name in ("segments/kernel", "segments/layout", "waves/world"):
        shutil.copy(HERE.parent / f"{name}.rs", temp)
    shutil.copy(HERE / "worker.rs", temp)
    adapter = (HERE.parent / "waves/adapter.rs").read_text()
    anchor = "use arbolearn_device::{"
    if adapter.count(anchor) != 1:
        raise ValueError("Unexpected adapter import")
    (temp / "control.rs").write_text(adapter)
    (temp / "candidate.rs").write_text(adapter.replace(anchor, "use device_variant::{"))


def cuda_deps(root, host, env):
    # Compiler messages identify the direct dependencies for both libraries.
    shared = runpy.run_path(str(HERE.parent / "waves/build.py"))
    shared["configure_cuda"](env, host)
    target = Path(env["CARGO_TARGET_DIR"]) / host
    cmd = [
        "cargo",
        "build",
        "--manifest-path",
        root / "crates/device/Cargo.toml",
        "--target",
        host,
        "--lib",
        "--features",
        "cuda",
        "--locked",
        "--release",
        "--offline",
        "--message-format=json-render-diagnostics",
    ]
    dirs, libs, native = {}, {}, {}
    for raw in subprocess.check_output(cmd, cwd=root, env=env).splitlines():
        row = json.loads(raw)
        if row["reason"] == "build-script-executed":
            native.update(dict.fromkeys(row["linked_paths"]))
        if row["reason"] != "compiler-artifact":
            continue
        for path in map(Path, row["filenames"]):
            if path.suffix in (".rlib", ".so"):
                dirs[path.parent] = None
            if path.suffix == ".rlib" and path.is_relative_to(target):
                libs[row["target"]["name"]] = path
    flags = [f"-Ldependency={p}" for p in dirs] + [f"-L{p}" for p in native]
    for name in (
        "arbolearn",
        "cubecl",
        "cubecl_common",
        "cubecl_environment",
        "cubecl_runtime",
        "bytemuck",
        "bytes",
        "llvm_sys",
    ):
        flags.extend(["--extern", f"{name}={libs[name]}"])
    return flags


def bindings(lines):
    return dict(
        line.split("=", 1)
        for flag, line in itertools.pairwise(lines)
        if flag == "--extern"
    )


def identity(lines, cuda, control):
    files = bindings(lines)
    keys = ("arbolearn", "arbolearn_device", "device_variant")
    return {
        "images": [IMAGES[0], IMAGES[0 if control else 1]],
        "cuda": cuda,
        "libraries": {name: digest(Path(files[name])) for name in keys},
        "arguments": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
    }


def libraries(args, env, flags, src, host):
    if args.paired_rsp:
        path = args.paired_rsp.resolve()
        lines = path.read_text().splitlines()
        record = json.loads(path.with_suffix(".json").read_text())
        if record != identity(lines, args.cuda, args.control_pair):
            raise ValueError("Wrong library pair, build mode or artifact digest")
        return lines

    def lib(name, source, dest, extras):
        path = args.work / dest / f"lib{name}.rlib"
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rustc",
                *flags,
                "--crate-type=rlib",
                f"--crate-name={name}",
                *extras,
                source / "lib.rs",
                "-o",
                path,
            ],
            env=env,
            check=True,
        )
        return path

    if args.cuda:
        deps = cuda_deps(args.source, host, env)
    else:
        cfg = [f'--cfg=feature="{feature}"' for feature in ("rl", "learning", "search")]
        core = lib("arbolearn", args.source / "src", "core", cfg)
        deps = [f"-Ldependency={core.parent}", "--extern", f"arbolearn={core}"]
    lines = list(deps)
    for role, name, base, dest in [
        ("arbolearn_device", "device_control", src[0], "control"),
        (
            "device_variant",
            "arbolearn_device",
            src[0 if args.control_pair else 1],
            "repeat" if args.control_pair else "candidate",
        ),
    ]:
        extras = [
            *deps,
            '--cfg=feature="vector-tanh"',
            f"--remap-path-prefix={base}=/workspace/crates/device/src",
        ]
        library = lib(name, base, dest, extras)
        lines.extend(["--extern", f"{role}={library}"])
    path = args.work / ("identical.rsp" if args.control_pair else "paired.rsp")
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".json").write_text(
        json.dumps(identity(lines, args.cuda, args.control_pair), indent=2) + "\n"
    )
    return lines


def build(args):
    args.work = args.work.resolve()
    args.source = args.source.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    host = (
        subprocess.check_output(["rustc", "-vV"], text=True)
        .split("host: ")[1]
        .splitlines()[0]
    )
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], text=True).strip()
    target = Path(os.environ.get("CARGO_TARGET_DIR", args.work / "target")).resolve()
    paths = [
        (Path.home(), "/build"),
        (sysroot, "/rust"),
        (args.source, "/workspace"),
        (target, "/build/target"),
    ]
    remap = [f"--remap-path-prefix={p}={dest}" for p, dest in paths]
    env = os.environ | {
        "CARGO_NET_OFFLINE": "true",
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_RELEASE_DEBUG": "0",
        "CARGO_TARGET_DIR": str(target),
        "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(remap),
    }
    env.setdefault("CARGO_BUILD_JOBS", "1")
    flags = [
        "--edition=2024",
        f"--target={host}",
        "-Copt-level=3",
        "-Ccodegen-units=1",
        "-Cdebuginfo=0",
        *remap,
    ]
    if args.cuda:
        flags.append('--cfg=feature="cuda"')
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        temp = Path(directory)
        src = sources(args.source, temp)
        adapters(temp)
        lines = libraries(args, env, flags, src, host)
        subprocess.run(
            [
                "rustc",
                *flags,
                "-Cstrip=symbols",
                "-Dwarnings",
                f"--remap-path-prefix={temp}=/worker",
                *lines,
                temp / "worker.rs",
                "-o",
                args.work / "worker",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    os.environ.update(MISE_OFFLINE="1", MISE_AUTO_INSTALL="false")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--source", type=Path, default=ROOT)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--control-pair", action="store_true")
    cli.add_argument("--paired-rsp", type=Path)
    build(cli.parse_args())
