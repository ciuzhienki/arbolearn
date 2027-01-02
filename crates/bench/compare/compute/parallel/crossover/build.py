# usage: python3 -BS build.py --work DIR --paired-rsp FILE (--identical-rsp FILE | --reverse-rsp FILE)
"""Swap the source roles while keeping the crate and clock positions fixed."""

import argparse
import json
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIR = runpy.run_path(str(HERE.parent / "tracking/build.py"))
ROOT = PAIR["ROOT"]


def record(lines, kind):
    result = PAIR["identity"](lines, True, kind == "AA")
    if kind == "BA":
        result["images"].reverse()
    elif kind == "BB":
        result["images"][0] = result["images"][1]
    elif kind not in {"AA", "AB"}:
        raise ValueError(kind)
    return result


def verified(path, kind):
    lines = path.read_text().splitlines()
    if json.loads(path.with_suffix(".json").read_text()) != record(lines, kind):
        raise ValueError(f"Invalid {kind} pair at {path.name}")
    return lines


def flags():
    host = (
        subprocess.check_output(["rustc", "-vV"], text=True)
        .split("host: ")[1]
        .splitlines()[0]
    )
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], text=True).strip()
    return [
        "--edition=2024",
        f"--target={host}",
        '--cfg=feature="cuda"',
        "-Copt-level=3",
        "-Cdebuginfo=0",
        "-Ccodegen-units=1",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={sysroot}=/rust",
        f"--remap-path-prefix={ROOT}=/workspace",
    ]


def dependencies(lines):
    args = list(lines)
    for role in ("arbolearn_device", "device_variant"):
        i = next(i for i, v in enumerate(args) if v.startswith(f"{role}="))
        if args[i - 1] != "--extern":
            raise ValueError(role)
        del args[i - 1 : i + 1]
    # Older caches provided direct dependencies as individual search directories.
    names = PAIR["bindings"](args)
    for name in (
        "cubecl_common",
        "cubecl_runtime",
        "cubecl_environment",
        "bytemuck",
        "bytes",
        "llvm_sys",
    ):
        if name in names:
            continue
        dirs = (
            Path(arg.split("dependency=", 1)[1]) for arg in args if "dependency=" in arg
        )
        (lib,) = (
            path
            for base in dirs
            if "x86_64-unknown-linux-gnu" in base.parts
            and base.parent.parent.name == name.replace("_", "-")
            for path in base.glob(f"lib{name}-*.rlib")
        )
        args.extend(["--extern", f"{name}={lib}"])
    return args


def build(work, paired, identical, reverse):
    ab = verified(paired, "AB")
    other = verified(reverse, "BA") if reverse else verified(identical, "AA")
    libs = [PAIR["bindings"](r) for r in (ab, other)]
    if PAIR["digest"](Path(libs[0]["arbolearn"])) != PAIR["digest"](
        Path(libs[1]["arbolearn"])
    ):
        raise ValueError("The libraries have different core dependencies")
    for pair in libs:
        if (
            Path(pair["device_variant"]).name != "libarbolearn_device.rlib"
            or Path(pair["arbolearn_device"]).name != "libdevice_control.rlib"
        ):
            raise ValueError("Wrong physical crate order")
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        temp = Path(folder)
        env = os.environ | {"TMPDIR": folder, "RAYON_NUM_THREADS": "1"}
        rust = flags()
        if reverse:
            name, kind, base = "both", "BB", ab
            library = Path(libs[1]["arbolearn_device"])
        else:
            name, kind, base = "reverse", "BA", other
            _, source = PAIR["sources"](ROOT, temp)
            library = work / "libdevice_control.rlib"
            subprocess.run(
                [
                    "rustc",
                    *rust,
                    "--crate-type=rlib",
                    "--crate-name=device_control",
                    '--cfg=feature="vector-tanh"',
                    f"--remap-path-prefix={source}=/workspace/crates/device/src",
                    *dependencies(ab),
                    source / "lib.rs",
                    "-o",
                    library,
                ],
                env=env,
                check=True,
            )
        args = [
            f"arbolearn_device={library}" if x.startswith("arbolearn_device=") else x
            for x in base
        ]
        (work / f"{name}.rsp").write_text("\n".join(args) + "\n")
        (work / f"{name}.json").write_text(
            json.dumps(record(args, kind), indent=2) + "\n"
        )
        PAIR["adapters"](temp)
        subprocess.run(
            [
                "rustc",
                *rust,
                "-Cstrip=symbols",
                "-Dwarnings",
                f"--remap-path-prefix={temp}=/worker",
                *args,
                temp / "worker.rs",
                "-o",
                work / "worker",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--paired-rsp", type=Path, required=True)
    roles = cli.add_mutually_exclusive_group(required=True)
    roles.add_argument("--identical-rsp", type=Path)
    roles.add_argument("--reverse-rsp", type=Path)
    options = cli.parse_args()
    build(
        options.work.resolve(),
        options.paired_rsp,
        options.identical_rsp,
        options.reverse_rsp,
    )
