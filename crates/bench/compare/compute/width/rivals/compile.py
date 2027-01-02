"""Compile the unchanged library, the integration patch, and two controls."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEPS = HERE.parent / "sweeps"
sys.path.insert(0, str(SWEEPS))
import build

ROLES = ("base", "trial", "forced", "counted")


def flags(work, linker):
    args = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={work}=tree",
        f"--remap-path-prefix={HERE.parent}=width",
    ]
    if linker:
        args.extend([f"-Clinker={linker}", "-Clinker-flavor=gcc"])
    return args


def libraries(work, source, linker):
    work.mkdir(parents=True)
    build.HERE = HERE
    build.source_tree(source, work)
    build.generators(work)
    text = SWEEPS / "clock.rs"
    (work / "support.rs").write_text(
        build.slice_text(text, "macro_rules! check_inputs", "fn topological(")
        + build.slice_text(text, "fn elapsed<T, E>(", "fn record(")
    )
    library = [*flags(work, linker), "--crate-type=rlib"]
    rivals = work / "src/rl/mdp/_lookahead/_rivals.rs"
    original = "if best > ceiling {"
    forced = "if best > ceiling && std::hint::black_box(false) {"
    for role in ROLES:
        if role == "trial":
            subprocess.run(
                ["git", "apply", "--whitespace=error", "-"],
                input=(HERE / "production.patch").read_bytes(),
                cwd=work,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(work.parent)},
                check=True,
            )
            if not rivals.is_file():
                raise ValueError("production patch missing")
        elif role == "forced":
            build.rewrite(rivals, original, forced)
        elif role == "counted":
            build.rewrite(rivals, forced, original)
            # The inspection now uses a checked lookup. Restore the earlier equivalent spelling in this counted copy only.
            build.rewrite(
                rivals, "let law = row.actions.get(a)?;", "let law = &row.actions[a];"
            )
            build.instrument(work)
        core = work / f"libarbolearn-{role}.rlib"
        options = [*library, f"-Cmetadata={role}"]
        subprocess.run(
            [
                *options,
                "--crate-name=arbolearn",
                "--cfg",
                'feature="rl"',
                "--cfg",
                'feature="learning"',
                "src/lib.rs",
                "-o",
                core,
            ],
            cwd=work,
            check=True,
        )
        envs = work / f"libarbolearn_envs-{role}.rlib"
        subprocess.run(
            [
                *options,
                "--crate-name=arbolearn_envs",
                "--extern",
                f"arbolearn={core}",
                "crates/envs/src/lib.rs",
                "-o",
                envs,
            ],
            cwd=work,
            check=True,
        )


def binaries(work, linker):
    links = []
    for role in ROLES:
        for suffix in ("", "_envs"):
            lib = work / f"libarbolearn{suffix}-{role}.rlib"
            links.extend(["--extern", f"{role}{suffix}={lib}"])
    for name, path in (("differential", SWEEPS), ("clock", HERE)):
        output = work / name
        subprocess.run(
            [
                *flags(work, linker),
                *links,
                "-L",
                f"dependency={work}",
                path / f"{name}.rs",
                "-o",
                output,
            ],
            cwd=work,
            env={
                **os.environ,
                "TASKS": str(work / "tasks.rs"),
                "SUPPORT": str(work / "support.rs"),
            },
            check=True,
        )
        print(hashlib.sha256(output.read_bytes()).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--linker", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    libraries(work, args.source, args.linker)
    binaries(work, args.linker)
