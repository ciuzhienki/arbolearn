"""Compile paired solvers and an instrumented copy from the same input files."""
# usage: python3 -BS build.py OUT [--arm-linker PATH] [--library DIR]

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(PARENT))
import build as study
from before import restore


def stage(work, library):
    helper = study.helpers()
    study.stage(work, helper)
    # Include the previous generators and reference scorer without importing
    # timing decisions or trusting any previously recorded values.
    with (work / "support.rs").open("a") as support:
        support.write(
            helper.slice_text(
                PARENT / "clock.rs", "macro_rules! extend", "extend!(common,"
            )
        )
    shutil.copyfile(HERE / "clock.rs", work / "clock.rs")
    test = work / "differential.rs"
    shutil.copyfile(PARENT.parent / "sweeps/differential.rs", test)
    helper.rewrite(test, "use $lib::rl::mdp", "use base::rl::mdp")
    helper.rewrite(
        test,
        "model\n            .value_iteration($gamma, $tol, $limit)",
        """if stringify!($lib) == "base" {
            model.dense_value_iteration($gamma, $tol, $limit)
        } else {
            model.value_iteration($gamma, $tol, $limit)
        }""",
    )

    receipt = work / "sources.sha256"
    names = [row.split("  ")[1] for row in receipt.read_text().splitlines()]
    paths = [
        HERE / name for name in ("build.py", "clock.rs", "before.py", "default.patch")
    ]
    names.extend(str(p.relative_to(ROOT)) for p in paths)
    lines = []
    for name in sorted(names):
        path = (library if name.startswith("src/") else ROOT) / name
        data = path.read_bytes()
        if name.startswith("src/"):
            (work / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    receipt.write_text("".join(lines))
    print(
        "solver inventory", hashlib.sha256(receipt.read_bytes()).hexdigest(), flush=True
    )
    return helper


def build(work, library, linker):
    helper = stage(work, library)
    env = dict(
        os.environ, TASKS=str(work / "tasks.rs"), SUPPORT=str(work / "support.rs")
    )
    args = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={work}=study",
    ]
    if linker:
        args.extend(
            [
                "--target",
                study.ARM,
                f"-Clinker={linker.resolve(strict=True)}",
                "-Clinker-flavor=gcc",
            ]
        )

    def compile(*flags):
        subprocess.run([*args, *flags], cwd=work, env=env, check=True)

    links = []
    for role in ("base", "prior", "counted"):
        if role == "prior":
            restore(work)
        elif role == "counted":
            for name in (
                "_lookahead.rs",
                "_lookahead/_rivals.rs",
                "_lookahead/_rivals/_tests.rs",
            ):
                path = Path("src/rl/mdp") / name
                shutil.copyfile(library / path, work / path)
        if role == "counted":
            helper.rewrite(
                work / "src/rl/mdp/_lookahead/_rivals.rs",
                "let law = row.actions.get(a)?;",
                "let law = &row.actions[a];",
            )
            helper.instrument(work)
        core = work / f"libarbolearn-{role}.rlib"
        envs = work / f"libarbolearn_envs-{role}.rlib"
        flags = ["--crate-type=rlib", f"-Cmetadata={role}"]
        compile(
            *flags,
            "--crate-name=arbolearn",
            "--cfg",
            'feature="rl"',
            "--cfg",
            'feature="learning"',
            "src/lib.rs",
            "-o",
            core,
        )
        compile(
            *flags,
            "--crate-name=arbolearn_envs",
            "--extern",
            f"arbolearn={core}",
            "crates/envs/src/lib.rs",
            "-o",
            envs,
        )
        links.extend(("--extern", f"{role}={core}", "--extern", f"{role}_envs={envs}"))
    for name in ("clock", "differential"):
        compile(*links, "-L", f"dependency={work}", f"{name}.rs", "-o", name)
        print(name, hashlib.sha256((work / name).read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--arm-linker", type=Path)
    cli.add_argument("--library", type=Path, default=ROOT)
    options = cli.parse_args()
    build(options.work.resolve(), options.library.resolve(), options.arm_linker)
