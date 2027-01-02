"""Cross-compile the same two library images under reversed physical names."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MENU = HERE.parent / "menus"
sys.path.insert(0, str(MENU))
import build as base
import cases as old

ROOT = base.ROOT
BOARD = ROOT / "crates/bench/compare/src/othello"
ROLES = {"a": "arbolearn_device", "b": "device_control"}
FLAGS = [
    "--edition=2024",
    "--target=aarch64-unknown-linux-gnu",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Cdebuginfo=0",
]
digest, require = base.digest, old.require


def tree():
    return old.w.listing(
        ROOT, [p for root in ("src", base.DEVICE) for p in (ROOT / root).rglob("*.rs")]
    )


def command(work, args):
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], text=True).strip()
    paths = [
        (Path.home(), "/build"),
        (sysroot, "/rust"),
        (ROOT, "/workspace"),
        (work, "/stage"),
    ]
    maps = [f"--remap-path-prefix={a}={b}" for a, b in paths]
    env = os.environ | {
        "TMPDIR": str(work),
        "RAYON_NUM_THREADS": "1",
        "ZIG_LOCAL_CACHE_DIR": str(work / "cache"),
        "ZIG_GLOBAL_CACHE_DIR": str(work / "global"),
    }
    start = time.monotonic_ns()
    subprocess.run(["rustc", *FLAGS, *maps, *args], check=True, env=env)
    print(args[-1].name, "build ns", time.monotonic_ns() - start, flush=True)


def tools():
    return subprocess.check_output(["rustc", "-vV"], text=True).splitlines()


def deps(work):
    return [
        f"-Ldependency={work}",
        "--extern",
        f"arbolearn={work / 'libarbolearn.rlib'}",
    ]


def libraries(work):
    work.mkdir(parents=True)
    source = tree()
    original = [
        row
        for row in (MENU / "source.sha256").read_bytes().splitlines()
        if row.partition(b"  ")[2].startswith((b"src/", b"crates/device/src/"))
    ]
    require(source.splitlines() == original, "unexpected source")
    info = {
        "toolchain": tools(),
        "flags": FLAGS,
        "features": [base.CORE, list(base.FEATURES)],
        "images": [base.BEFORE, base.AFTER],
        "roles": ROLES,
        "source": old.sha(source),
    }

    def make(name, folder, args):
        path = work / f"lib{name}.rlib"
        command(
            work,
            [
                "--crate-type=rlib",
                f"--crate-name={name}",
                *args,
                folder / "lib.rs",
                "-o",
                path,
            ],
        )
        return digest(path)

    with tempfile.TemporaryDirectory(dir=work) as tmp:
        changed = base.stage(Path(tmp))
        args = [*deps(work), *base.FEATURES]
        info["core"] = make("arbolearn", ROOT / "src", base.CORE)
        info["libraries"] = {
            "a": make(ROLES["a"], ROOT / base.DEVICE, args),
            "b": make(
                ROLES["b"],
                changed,
                [*args, f"--remap-path-prefix={changed}=/workspace/crates/device/src"],
            ),
        }
    require(source == tree(), "sources changed during compilation")
    old.dump(work / "libraries.json", info)


def client():
    prefix, delimiter, _ = (
        (MENU / "worker.rs").read_bytes().partition(b"\nfn run(name:")
    )
    require(delimiter, "worker boundary")
    board = b"// Extend the paired worker with complete Othello graphs, including passes.\npub mod board;\n"
    data = {"worker.rs": prefix + board + (HERE / "client.rs").read_bytes()}
    for path in (
        MENU / "adapter.rs",
        MENU / "inputs.rs",
        BOARD / "board.rs",
        BOARD / "select.rs",
        BOARD / "state.rs",
    ):
        data[path.name] = path.read_bytes()
    return data


def stage(work):
    for file, data in client().items():
        (work / file).write_bytes(data)


def link(work):
    info = old.load(work / "libraries.json")
    require(
        tools() == info["toolchain"] and info["source"] == old.sha(tree()),
        "compiler or source changed",
    )
    require(
        info["roles"] == ROLES
        and digest(work / "libarbolearn.rlib") == info["core"]
        and info["images"] == [base.BEFORE, base.AFTER]
        and info["features"] == [base.CORE, list(base.FEATURES)]
        and info["flags"] == FLAGS,
        "core or roles changed",
    )
    info["client"] = {k: old.sha(v) for k, v in client().items()}
    info["zig"] = subprocess.check_output(["zig", "version"], text=True).strip()
    linker = work / "link-arm"
    linker.write_text('#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n')
    linker.chmod(0o700)
    stage(work)
    for order in old.ORDERS:
        flags = [
            *deps(work),
            "-Dwarnings",
            "-Cstrip=symbols",
            f"-Clinker={linker}",
            "-Clinker-flavor=gcc",
        ]
        for name, role in zip(("left", "right"), order, strict=True):
            lib = work / f"lib{ROLES[role]}.rlib"
            require(digest(lib) == info["libraries"][role], "library changed")
            flags.extend(["--extern", f"{name}={lib}"])
        binary = work / order
        command(work, [*flags, work / "worker.rs", "-o", binary])
        require(
            str(Path.home()).encode() not in binary.read_bytes(), "private path in ELF"
        )
        info[order] = digest(binary)
    require(info["ab"] != info["ba"], "missing reversal")
    old.dump(work / "build.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["libraries", "link", "stage"])
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    {"libraries": libraries, "stage": stage, "link": link}[args.mode](
        args.work.resolve()
    )
