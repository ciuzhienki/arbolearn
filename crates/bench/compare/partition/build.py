"""Stage a paired solver check, then compile and measure on one target host."""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = Path("crates/bench")
STUDY = BENCH / "compare/compute/width/screening/permanent"
CRATES = ("sampling", "numerics", "mdp", "envs")


def listing(root, paths):
    return "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}\n"
        for path in sorted(paths)
    )


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def driver(original):
    """Retain the same tests and order. Spend the second dense call on an old/old control."""
    text = replace(original, "for pair in 0..9", "for pair in 0..5")
    text = replace(text, "b'a' | b'e' => elapsed", "b'a' => elapsed")
    text = replace(text, "b'd' => elapsed", "b'd' | b'e' => elapsed")
    text = replace(
        text, "models!(meter, old_count, common_count, counted, counted_envs);", ""
    )
    text = (
        text[: text.index("    let (m, n) = meter::draw")]
        + text[text.index("    check_outputs!(reference, replay") :]
    )
    for label in ("scores", "edges", "inspect", "reads"):
        text = replace(text, "\\t{" + label + "}", "")
        text = replace(text, "\\t" + label, "")
    return text


def stage(before, packet):
    root = HERE.parents[3]
    sys.path.insert(0, str(before / STUDY))
    import prepare

    old = packet / "old"
    prepare.stage(old, before)
    inventory = before / BENCH / "measurements/mdp-screening.sha256"
    if (old / "sources.sha256").read_bytes() != inventory.read_bytes():
        raise ValueError("unexpected solver sources")
    for name in ("support.rs", "tasks.rs", "differential.rs"):
        shutil.copyfile(old / name, packet / name)
    (packet / "clock.rs").write_text(driver((old / "clock.rs").read_text()))
    for path in [Path("src"), *(Path("crates") / name / "src" for name in CRATES)]:
        for source in (root / path).rglob("*.rs"):
            copy = packet / "new" / source.relative_to(root)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)
    for name in ("build.py", "protocol.md"):
        shutil.copyfile(HERE / name, packet / name)
    files = [p for p in packet.rglob("*") if p.is_file()]
    (packet / "inputs.sha256").write_text(listing(packet, files))


def seed(panel, index):
    name = f"arbolearn/partition/{panel}/{index}".encode()
    return int.from_bytes(hashlib.sha256(name).digest()[:8], "big")


def compile_pair(output, arm_linker):
    output.mkdir(parents=True)
    inputs = HERE / "inputs.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", inputs], cwd=HERE, check=True)
    shutil.copyfile(inputs, output / inputs.name)
    compiler = subprocess.check_output(["rustc", "--version"], text=True).strip()
    arch = "aarch64" if arm_linker else platform.machine()
    (output / "toolchain.txt").write_text(f"{arch}\n{compiler}\n")
    env = dict(os.environ, TASKS="tasks.rs", SUPPORT="support.rs")
    base = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        "--remap-path-prefix",
        f"{HERE}=study",
        "-L",
        "dependency=.",
    ]
    if arm_linker:
        base.extend(
            [
                "--target=aarch64-unknown-linux-gnu",
                f"-Clinker={arm_linker.resolve(strict=True)}",
                "-Clinker-flavor=gcc",
            ]
        )
    timings = []

    def compile_one(source, name, dependencies, *, crate=None, role=None, features=()):
        cmd = [*base, source, "-o", name]
        if crate:
            cmd.extend(["--crate-type=rlib", "--crate-name", crate])
        if role:
            cmd.append(f"-Cmetadata={role}")
        for feature in features:
            cmd.extend(["--cfg", f'feature="{feature}"'])
        for alias, file in dependencies.items():
            cmd.extend(["--extern", f"{alias}={file}"])
        start = time.monotonic_ns()
        subprocess.run(cmd, check=True, cwd=HERE, env=env)
        timings.append(
            (name, time.monotonic_ns() - start, (HERE / name).stat().st_size)
        )

    libraries = {}
    links = {}
    for role, root in (("prior", "old"), ("base", "new")):
        if role == "base":
            for name in CRATES[:-1]:
                crate = f"arbolearn_{name}"
                file = f"lib{crate}.rlib"
                deps = (
                    {"arbolearn_numerics": libraries["arbolearn_numerics"]}
                    if name == "mdp"
                    else {}
                )
                compile_one(f"new/crates/{name}/src/lib.rs", file, deps, crate=crate)
                libraries[crate] = file
        core = f"libarbolearn-{role}.rlib"
        compile_one(
            f"{root}/src/lib.rs",
            core,
            libraries,
            crate="arbolearn",
            role=role,
            features=("learning", "rl"),
        )
        envs = f"libarbolearn_envs-{role}.rlib"
        compile_one(
            f"{root}/crates/envs/src/lib.rs",
            envs,
            {"arbolearn": core},
            crate="arbolearn_envs",
            role=role,
        )
        links[role] = core
        links[role + "_envs"] = envs
    for name in ("clock", "differential"):
        compile_one(name + ".rs", name, links)
    (output / "build.tsv").write_text(
        "file\tns\tbytes\n"
        + "".join(f"{file}\t{n}\t{size}\n" for file, n, size in timings)
    )
    for name in ("clock", "differential", "build.py"):
        shutil.copy2(HERE / name, output / name)
    (output / "programs.sha256").write_text(listing(output, output.iterdir()))


def measure(output, cpu, panel):
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "programs.sha256"], cwd=HERE, check=True
    )
    if (HERE / "toolchain.txt").read_text().splitlines()[0] != platform.machine():
        raise ValueError("wrong target")
    output.mkdir(parents=True)
    for name in ("toolchain.txt", "build.tsv", "inputs.sha256", "programs.sha256"):
        shutil.copyfile(HERE / name, output / name)
    task = ["taskset", "-c", str(cpu)]
    with (output / "differential.txt").open("xb") as log:
        subprocess.run([*task, "./differential"], cwd=HERE, check=True, stdout=log)
    schedule = "".join(f"{'ab'[panel]} {i} {seed(panel, i)}\n" for i in range(16))
    with (output / "solves.tsv").open("xb") as log:
        subprocess.run(
            [*task, "./clock"],
            input=schedule.encode(),
            cwd=HERE,
            check=True,
            stdout=log,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="operation", required=True)
    make = tasks.add_parser("stage")
    make.add_argument("before", type=Path)
    build = tasks.add_parser("compile")
    build.add_argument("--arm-linker", type=Path)
    run = tasks.add_parser("measure")
    run.add_argument("--cpu", type=int, required=True)
    run.add_argument("--panel", type=int, choices=(0, 1), default=0)
    for command in (make, build, run):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.operation == "stage":
        stage(args.before.resolve(), args.output.resolve())
    elif args.operation == "compile":
        compile_pair(args.output.resolve(), args.arm_linker)
    else:
        measure(args.output.resolve(), args.cpu, args.panel)
