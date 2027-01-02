"""Build the shipping methods and isolated controls using only Rust and the source tree."""

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]
SWEEPS = WIDTH / "sweeps"
ROLES = ("base", "forced", "global", "counted")
ARM = "aarch64-unknown-linux-gnu"


def helpers():
    spec = importlib.util.spec_from_file_location("sweeps", SWEEPS / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory():
    paths = [
        p
        for folder in ("src", "crates/envs/src")
        for p in (ROOT / folder).rglob("*.rs")
    ]
    paths.extend(
        [
            WIDTH / "src/tasks.rs",
            WIDTH / "controls/dispatch.rs",
            WIDTH / "rivals/clock.rs",
            SWEEPS / "build.py",
            SWEEPS / "clock.rs",
            SWEEPS / "differential.rs",
            HERE / "clock.rs",
            HERE / "build.py",
        ]
    )
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
        for p in sorted(paths)
    )


def stage(work, helper):
    work.mkdir(parents=True)
    receipt = inventory()
    for directory in ("src", "crates/envs/src"):
        shutil.copytree(ROOT / directory, work / directory)
    for name in ("src/tasks.rs", "controls/dispatch.rs"):
        copy = work / "bench/compare/compute/width" / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WIDTH / name, copy)
    helper.generators(work)
    first = SWEEPS / "clock.rs"
    second = WIDTH / "rivals/clock.rs"
    (work / "support.rs").write_text(
        helper.slice_text(first, "macro_rules! check_inputs", "fn topological(")
        + helper.slice_text(first, "fn elapsed<T, E>(", "fn record(")
        + helper.slice_text(second, "macro_rules! generator", "generator!(original,")
        + helper.slice_text(second, "fn tolerance(", "fn record(")
    )
    shutil.copyfile(HERE / "clock.rs", work / "clock.rs")
    test = work / "differential.rs"
    shutil.copyfile(SWEEPS / "differential.rs", test)
    # Exercise both public methods on the very same inputs, including errors.
    helper.rewrite(test, "use $lib::rl::mdp", "use base::rl::mdp")
    helper.rewrite(
        test,
        "model\n            .value_iteration($gamma, $tol, $limit)",
        """if stringify!($lib) == "base" {
            model.value_iteration($gamma, $tol, $limit)
        } else {
            model.screened_value_iteration($gamma, $tol, $limit)
        }""",
    )
    if receipt != inventory():
        raise ValueError("source changed during staging")
    (work / "sources.sha256").write_text(receipt)
    print("sources", hashlib.sha256(receipt.encode()).hexdigest(), flush=True)


def compile_workers(work, linker):
    helper = helpers()
    stage(work, helper)
    flags = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={work}=tree",
    ]
    if linker:
        flags.extend(
            [
                "--target",
                ARM,
                f"-Clinker={linker.resolve(strict=True)}",
                "-Clinker-flavor=gcc",
            ]
        )
    env = dict(
        os.environ, TASKS=str(work / "tasks.rs"), SUPPORT=str(work / "support.rs")
    )

    def compile_source(*args):
        subprocess.run([*flags, *args], cwd=work, env=env, check=True)

    links = []
    path = Path("src/rl/mdp/_lookahead/_rivals.rs")
    original = (work / path).read_text()
    for role in ROLES:
        (work / path).write_text(original)
        if role == "forced":
            helper.rewrite(
                work / path,
                "if best > self.ceiling {",
                "if best > self.ceiling && std::hint::black_box(false) {",
            )
        if role == "global":
            helper.rewrite(
                work / path,
                "if bound.successors.is_empty() {",
                "if bound.successors.is_empty() || std::hint::black_box(true) {",
            )
        if role == "counted":
            helper.rewrite(
                work / path,
                "let law = row.actions.get(a)?;",
                "let law = &row.actions[a];",
            )
            helper.instrument(work)
        common = ["--crate-type=rlib", f"-Cmetadata={role}"]
        core = work / f"libarbolearn-{role}.rlib"
        envs = work / f"libarbolearn_envs-{role}.rlib"
        compile_source(
            *common,
            "--crate-name=arbolearn",
            "--cfg",
            'feature="rl"',
            "--cfg",
            'feature="learning"',
            "src/lib.rs",
            "-o",
            core,
        )
        compile_source(
            *common,
            "--crate-name=arbolearn_envs",
            "--extern",
            f"arbolearn={core}",
            "crates/envs/src/lib.rs",
            "-o",
            envs,
        )
        links.extend(("--extern", f"{role}={core}", "--extern", f"{role}_envs={envs}"))
    for name in ("differential", "clock"):
        compile_source(*links, "-L", f"dependency={work}", f"{name}.rs", "-o", name)
        print(hashlib.sha256((work / name).read_bytes()).hexdigest(), name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="new private build directory")
    parser.add_argument("--arm-linker", type=Path, help="cross-link for Linux AArch64")
    args = parser.parse_args()
    compile_workers(args.work.resolve(), args.arm_linker)
