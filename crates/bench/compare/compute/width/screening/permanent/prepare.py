"""Build the historical, candidate and instrumented solvers with the paired clock."""
# usage: python3 -BS prepare.py NEW_DIRECTORY [--arm-linker PATH]

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from prior import HERE, ROOT, entries, restore, sha

EARLIER = HERE.parent / "default"
sys.path.insert(0, str(EARLIER / "revision"))
from compile import revise

sys.path.insert(0, str(EARLIER))

SPEC = importlib.util.spec_from_file_location("first", EARLIER / "build.py")
first = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(first)


def stage(work, library):
    helper = revise(work, library, first.stage)
    receipt = work / "sources.sha256"
    files = {line.split("  ")[1] for line in receipt.read_text().splitlines()}
    for name, _, expected in entries():
        if sha(library / name) != expected:
            raise ValueError(f"changed solver {name}")
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(library / name, work / name)
        files.add(str(name))
    for name in ("prepare.py", "implementation.patch", "versions.sha256", "prior.py"):
        files.add(str((HERE / name).relative_to(ROOT)))
    receipt.write_text(
        "".join(
            f"{sha((library if p.startswith('src/') else ROOT) / p)}  {p}\n"
            for p in sorted(files)
        )
    )
    # Run the same differential cells on all four entry points, including the old library.
    original = HERE.parents[1] / "sweeps/differential.rs"
    test = work / "differential.rs"
    shutil.copyfile(original, test)
    helper.rewrite(test, "$lib:ident,$rows", "$lib:ident,$method:ident,$rows")
    helper.rewrite(test, ".value_iteration($gamma", ".$method($gamma")
    helper.rewrite(
        test,
        "run!(base, rows, keep, gamma, tol, limit);",
        """run!(prior, value_iteration, rows, keep, gamma, tol, limit);
    assert_eq!(run!(base, dense_value_iteration, rows, keep, gamma, tol, limit), reference);
    assert_eq!(run!(base, screened_value_iteration, rows, keep, gamma, tol, limit), reference);""",
    )
    helper.rewrite(test, "run!(trial, rows", "run!(base, value_iteration, rows")
    print("inventory", sha(receipt), "differential", sha(test), flush=True)
    return helper


def build(work, library, linker):
    helper = stage(work, library)
    env = dict(
        os.environ, SUPPORT=str(work / "support.rs"), TASKS=str(work / "tasks.rs")
    )
    flags = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={work}=study",
    ]
    if linker:
        flags.extend(
            [
                "--target",
                first.study.ARM,
                f"-Clinker={linker.resolve(strict=True)}",
                "-Clinker-flavor=gcc",
            ]
        )

    def run(*args):
        subprocess.run([*flags, *args], cwd=work, env=env, check=True)

    links = []
    for role in ("base", "prior", "counted"):
        if role == "prior":
            restore(work)
        if role == "counted":
            for name, _, _ in entries():
                shutil.copyfile(library / name, work / name)
            look = work / "src/rl/mdp/_lookahead"
            line = "let law = row.actions.get(a)?;"
            helper.rewrite(look / "_rivals.rs", line, "let law = &row.actions[a];")
            helper.instrument(work)
            helper.rewrite(
                look / "_fixed.rs",
                line,
                line + "\n                super::super::touch(0, 0, 1, law.len());",
            )
        core = work / f"libarbolearn-{role}.rlib"
        envs = work / f"libarbolearn_envs-{role}.rlib"
        settings = ["--crate-type=rlib", f"-Cmetadata={role}"]
        run(
            *settings,
            "--crate-name=arbolearn",
            "--cfg",
            'feature="rl"',
            "--cfg",
            'feature="learning"',
            "src/lib.rs",
            "-o",
            core,
        )
        run(
            *settings,
            "--crate-name=arbolearn_envs",
            "--extern",
            f"arbolearn={core}",
            "crates/envs/src/lib.rs",
            "-o",
            envs,
        )
        links.extend(("--extern", f"{role}={core}", "--extern", f"{role}_envs={envs}"))
    for name in ("clock", "differential"):
        run(*links, "-L", f"dependency={work}", f"{name}.rs", "-o", name)
        print(name, sha(work / name), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--arm-linker", type=Path)
    cli.add_argument("--library", type=Path, default=ROOT)
    args = cli.parse_args()
    build(args.work.resolve(), args.library.resolve(), args.arm_linker)
