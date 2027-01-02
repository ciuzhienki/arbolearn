"""Build matching original, candidate, and counted copies without a registry."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source_tree(source, work):
    for row in (HERE / "source.sha256").read_text().splitlines():
        expected, name = row.split("  ")
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"source mismatch in {name}")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def rewrite(path, old, new):
    data = path.read_text()
    if data.count(old) != 1:
        raise ValueError(f"unrecognized input in {path}")
    path.write_text(data.replace(old, new))


def instrument(work):
    mdp = work / "src/rl/mdp.rs"
    anchor = "    fn score(outcomes: &[Branch], gamma: f64, values: &[f64]) -> Result<f64, Error> {"
    rewrite(mdp, anchor, anchor + "\n        touch(1, outcomes.len(), 0, 0);")
    cache = work / "src/rl/mdp/_lookahead/_rivals.rs"
    anchor = "                let law = &row.actions[a];"
    rewrite(
        cache,
        anchor,
        anchor + "\n                super::super::touch(0, 0, 1, law.len());",
    )
    with mdp.open("a") as out:
        out.write(
            """
thread_local! { static WORK: std::cell::Cell<[usize;4]> = const { std::cell::Cell::new([0;4]) }; }
fn touch(q:usize,edges:usize,laws:usize,reads:usize) {
    let [a,b,c,d] = WORK.get();
    WORK.set([a+q,b+edges,c+laws,d+reads]);
}
pub fn take_counts()->[usize;4] { WORK.replace([0;4]) }
"""
        )


def slice_text(path, start, end):
    segment = path.read_text().split(start)
    if len(segment) != 2 or end not in segment[1]:
        raise ValueError(f"unrecognized task generator {path}")
    return start + segment[1].split(end, 1)[0]


def generators(work):
    width = work / "bench/compare/compute/width"
    tasks = width / "src/tasks.rs"
    parts = [
        slice_text(tasks, "const DRAWS:", "pub struct Input"),
        slice_text(tasks, "fn contracts(", "fn solve("),
        slice_text(
            width / "controls/dispatch.rs", "const DESTINATIONS:", "pub fn draw("
        ),
    ]
    return (work / "tasks.rs").write_text("\n".join(parts))


def build(work, source, target, linker):
    flags = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={work}=tree",
        f"--remap-path-prefix={HERE}=experiment",
    ]
    if target:
        flags.extend(["--target", target])
    if linker:
        flags.extend([f"-Clinker={linker}", "-Clinker-flavor=gcc"])
    source_tree(source, work)
    generators(work)
    core = ["--cfg", 'feature="rl"', "--cfg", 'feature="learning"']
    library = [*flags, "--crate-type=rlib"]
    links = []
    for role in ("base", "trial", "counted"):
        if role == "trial":
            subprocess.run(
                ["git", "apply", "--whitespace=error", "-"],
                input=(HERE / "candidate.patch").read_bytes(),
                cwd=work,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(work.parent)},
                check=True,
            )
            if not (work / "src/rl/mdp/_lookahead/_rivals.rs").is_file():
                raise ValueError("patch missing")
        if role == "counted":
            instrument(work)
        lib = work / f"libarbolearn-{role}.rlib"
        command = [
            *library,
            *core,
            "--crate-name=arbolearn",
            f"-Cmetadata={role}",
            "src/lib.rs",
            "-o",
            lib,
        ]
        subprocess.run(command, cwd=work, check=True)
        links.extend(["--extern", f"{role}={lib}"])

        envs = work / f"libarbolearn_envs-{role}.rlib"
        subprocess.run(
            [
                *library,
                "--crate-name=arbolearn_envs",
                "--extern",
                f"arbolearn={lib}",
                f"-Cmetadata={role}",
                "crates/envs/src/lib.rs",
                "-o",
                envs,
            ],
            cwd=work,
            check=True,
        )
        links.extend(["--extern", f"{role}_envs={envs}"])
    worker(flags, links, work)


def worker(flags, links, work):
    for name in ("differential", "clock"):
        output = work / name
        subprocess.run(
            [
                *flags,
                *links,
                "-L",
                f"dependency={work}",
                HERE / f"{name}.rs",
                "-o",
                output,
            ],
            cwd=work,
            env={**os.environ, "TASKS": str(work / "tasks.rs")},
            check=True,
        )
        print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--target")
    parser.add_argument("--linker")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    build(work, args.source, args.target, args.linker)


if __name__ == "__main__":
    main()
