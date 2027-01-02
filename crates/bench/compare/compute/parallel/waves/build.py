"""Build a waves program offline with Python 3.11+, Cargo, rustc and a C linker.

Cache the locked crates/device dependencies before use. Reuse CARGO_TARGET_DIR
across programs or leave it unset to build in WORK/target. CUDA builds on Linux
also need a C++ compiler and the installed Tracel LLVM bundle in XDG_DATA_HOME.
Set CUDA_PATH to a CUDA 12.8 toolkit, or CUDARC_CUDA_VERSION=12080 to link
without a local toolkit. Running needs the CUDA driver and libdevice.
The optional glibc target uses Zig on x86_64 GNU/Linux. Tested with Rust 1.101
and Zig 0.17.1. The output goes to WORK/PROGRAM and is never executed here.
"""

import argparse
import json
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
DEVICE = ROOT / "crates/device"


def configure_cuda(env, host):
    if "linux" not in host:
        raise ValueError("The offline CUDA build requires a Linux host")
    lock = tomllib.loads((DEVICE / "Cargo.lock").read_text())
    (bundle_version,) = (
        p["version"] for p in lock["package"] if p["name"] == "tracel-llvm-bundler"
    )
    data = Path(env.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    bundle = data / "tracel" / f"tracel-llvm-{bundle_version}"
    # Cargo --offline does not cover the bundler's own installer.
    if not data.is_absolute() or not (bundle / ".tracel-llvm-installed").is_file():
        raise ValueError(
            f"Set XDG_DATA_HOME to the data root containing tracel/{bundle.name}"
        )
    config = bundle / "bin/llvm-config"
    if (
        not os.access(config, os.X_OK)
        or subprocess.check_output([config, "--version"], text=True).strip()
        != bundle_version.split("-")[0]
    ):
        raise ValueError(f"Missing or incompatible llvm-config in {bundle.name}")
    cuda = Path(env.get("CUDA_PATH", "/usr/local/cuda"))
    version = env.get("CUDARC_CUDA_VERSION")
    if not version and (cuda / "nvvm/libdevice/libdevice.10.bc").is_file():
        version = "12080"
    if version != "12080":
        raise ValueError("Set CUDA_PATH for CUDA 12.8 or CUDARC_CUDA_VERSION=12080")
    env.update(
        CUDARC_CUDA_VERSION=version,
        LLVM_SYS_231_PREFIX=str(bundle),
        TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD="1",
    )


def glibc_flags(target, temp, host, version):
    """Use Zig's link-time libc and libm stubs with the native Rust linker."""
    if host != "x86_64-unknown-linux-gnu":
        raise ValueError("--glibc needs an x86_64 GNU/Linux host")
    cache = target / "offline/zig-global"
    env = os.environ | {
        "ZIG_GLOBAL_CACHE_DIR": str(cache),
        "ZIG_LOCAL_CACHE_DIR": str(target / "offline/zig-local"),
    }
    source = temp / "probe.c"
    source.write_text("int main(void) { return 0; }\n")
    subprocess.run(
        [
            "zig",
            "cc",
            "-target",
            f"x86_64-linux-gnu.{version}",
            "-Os",
            source,
            "-o",
            temp / "probe",
        ],
        env=env,
        check=True,
    )

    def unique(name):
        files = list(cache.glob(f"o/*/{name}"))
        if len(files) != 1:
            raise ValueError(f"Expected one Zig {name} in a dedicated target cache")
        return files[0]

    for lib in ("libc.so", "libm.so"):
        (temp / lib).symlink_to(unique(f"{lib}.6"))
    return ["-L", f"native={temp}", f"-Clink-arg={unique('libc_nonshared.a')}"]


def libraries(env, host, cuda):
    command = [
        "cargo",
        "build",
        "--manifest-path",
        DEVICE / "Cargo.toml",
        "--target",
        host,
        "--lib",
        "--release",
        "--locked",
        "--offline",
        "--message-format=json-render-diagnostics",
    ]
    names = ["arbolearn", "arbolearn_device"]
    if cuda:
        command.extend(["--features", "cuda"])
        names.append("cubecl")
    rows = subprocess.check_output(command, cwd=ROOT, env=env).splitlines()
    dirs, native, crates = {}, {}, {}
    for row in map(json.loads, rows):
        if row["reason"] == "build-script-executed":
            native.update(dict.fromkeys(row["linked_paths"]))
        if row["reason"] == "compiler-artifact":
            for path in map(Path, row["filenames"]):
                if path.suffix in {".rlib", ".so", ".dylib", ".dll"}:
                    dirs[path.parent] = None
                if path.suffix == ".rlib":
                    crates[row["target"]["name"]] = path
    args = [f"-Ldependency={path}" for path in dirs]
    args += [f"-L{path}" for path in native]
    for name in names:
        args.extend(["--extern", f"{name}={crates[name]}"])
    return args


def build(work, program, cuda, glibc):
    source = HERE / f"{program}.rs"
    if not source.is_file():
        raise ValueError(f"Missing program source {source.name}")
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    rust = subprocess.check_output(["rustc", "-vV"], cwd=ROOT, text=True)
    host = rust.split("host: ")[1].splitlines()[0]
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], cwd=ROOT, text=True)
    target = Path(env.get("CARGO_TARGET_DIR", work / "target")).resolve()
    paths = [
        (Path.home(), "/build"),
        (env.get("CARGO_HOME", Path.home() / ".cargo"), "/cargo"),
        (sysroot.strip(), "/rust"),
        (ROOT, "/workspace"),
        # Varying --work must not invalidate shared Cargo artifacts.
        (target.parent if target.name == "target" else target, "/build/kernel"),
    ]
    remap = [f"--remap-path-prefix={path}={dest}" for path, dest in paths]
    env.setdefault("CARGO_BUILD_JOBS", "2")
    env.update(
        CARGO_TARGET_DIR=str(target),
        CARGO_NET_OFFLINE="true",
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(remap),
    )
    flags = [
        "--edition=2024",
        "--target",
        host,
        "-Copt-level=3",
        "-Ccodegen-units=16",
        "-Cdebuginfo=0",
        "-Cstrip=symbols",
        *remap,
    ]
    if cuda:
        configure_cuda(env, host)
        flags.extend(["--cfg", 'feature="cuda"'])
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        if glibc:
            flags.extend(glibc_flags(target, Path(tmp), host, glibc))
        flags.extend(libraries(env, host, cuda))
        subprocess.run(
            ["rustc", *flags, source, "-o", work / program],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    # Keep version-manager shims offline when a custom XDG data root is used.
    os.environ.update(MISE_OFFLINE="1", MISE_AUTO_INSTALL="false")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument(
        "--program", choices=["smoke", "measure", "network"], required=True
    )
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--glibc", choices=["2.39"])
    args = cli.parse_args()
    try:
        build(args.work, args.program, args.cuda, args.glibc)
    except (OSError, ValueError) as error:
        cli.error(str(error))
