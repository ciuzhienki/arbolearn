# usage: python3 -BS build.py DIRECTORY [--discover]
"""Build an isolated Burn CPU test, keeping inference and target histories separate."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BURN = ROOT / "crates/burn"
MODULE = Path("bench/q_control/plan/cpu/lag")
CRATES = {
    "arbolearn",
    "arbolearn_burn",
    "arbolearn_device",
    "arbolearn_envs",
    "arbolearn_validation",
}


def originals():
    return {p.name: p for p in HERE.glob("*.rs")} | {
        "average.rs": HERE.parent / "average.rs",
        "common.rs": HERE.parent / "task.rs",
        "task.rs": HERE.parent / "regions/task.rs",
        "planning.rs": HERE.parent / "missing/planning.rs",
        "sampling.rs": HERE.parent / "missing/sampling.rs",
    }


def change(path, old, new, count=1):
    text = path.read_text()
    if text.count(old) != count:
        raise ValueError(f"unexpected input at {path.name}")
    path.write_text(text.replace(old, new))


def prepare(path):
    path.mkdir(parents=True, exist_ok=False)
    for part in ("src", "bench"):
        shutil.copytree(BURN / part, path / part)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(BURN / name, path / name)
    for old in ("../..", "../envs", "../device", "../validation"):
        new = os.path.relpath((BURN / old).resolve(), path)
        if '"' in new or "\\" in new or "\n" in new:
            raise ValueError("unsupported build directory")
        change(
            path / "Cargo.toml",
            f'path = "{old}"',
            f'path = "{new}"',
            2 if old == "../device" else 1,
        )
    folder = path / MODULE
    folder.mkdir()
    for name, source in originals().items():
        shutil.copyfile(source, folder / name)
    for name in ("sampling.rs", "planning.rs"):
        change(
            folder / name,
            "crate::task::",
            "super::task::",
            2 if name == "sampling.rs" else 1,
        )
    change(folder / "task.rs", '#[path = "../task.rs"]', '#[path = "common.rs"]')
    change(folder / "task.rs", "fn encode(", "pub fn encode(")
    change(folder / "task.rs", "GAMMA, Row, Sample", "GAMMA, Sample")
    with (folder.parent / "decision.rs").open("a") as f:
        f.write('\n#[cfg(test)]\n#[path = "lag/mod.rs"]\nmod lag;\n')
    # Record the winning physical slot after the production comparator chose it.
    cpu = folder.parent.parent / "cpu.rs"
    change(cpu, "struct Work {", "struct Work {\n    lag_choices: Vec<usize>,")
    change(
        cpu,
        "targets: Vec::with_capacity(rows),",
        "targets: Vec::with_capacity(rows),\n            lag_choices: Vec::new(),",
    )
    change(
        cpu,
        "let mut roots = links",
        "self.lag_choices.clear();\n        let mut roots = links",
    )
    change(cpu, "let (_, payoff) =", "let (rank, payoff) =")
    change(
        cpu,
        "*y += discount * payoff as f32;",
        "self.lag_choices.push(order[rank] as usize);\n            *y += discount * payoff as f32;",
    )


def inventory(rows, folder):
    aliases = originals()
    paths = {HERE / "build.py", BURN / "Cargo.lock"}
    seen = set()
    for item in rows:
        name = item.get("target", {}).get("name")
        if item["reason"] != "compiler-artifact" or name not in CRATES:
            continue
        crate = Path(item["manifest_path"]).parent.resolve()
        if crate not in (folder, ROOT) and crate.parent != ROOT / "crates":
            raise ValueError("unexpected compiler input")
        paths.add((BURN if crate == folder else crate) / "Cargo.toml")
        artifact = Path(item["filenames"][0])
        dep = artifact.with_name(artifact.stem.removeprefix("lib") + ".d")
        for entry in shlex.split(dep.read_text().splitlines()[0].split(": ", 1)[1]):
            path = (crate / entry).resolve(strict=True)
            if path.is_relative_to(folder / MODULE):
                path = aliases[path.name]
            elif path.is_relative_to(folder):
                path = BURN / path.relative_to(folder)
            paths.add(path)
        seen.add(name)
    if seen != CRATES:
        raise ValueError(f"unexpected compiler targets {sorted(seen)}")
    return manifest(paths)


def manifest(paths):
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
        for p in sorted(paths)
    )


def verify():
    saved = (HERE / "rust.sha256").read_text()
    files = [ROOT / row.split("  ", 1)[1] for row in saved.splitlines()]
    if saved != manifest(files):
        raise ValueError("different build inputs")


def build(folder, discover):
    if not discover:
        verify()
    prepare(folder)
    env = os.environ | {"CARGO_INCREMENTAL": "0", "CARGO_NET_OFFLINE": "true"}
    command = [
        "cargo",
        "test",
        "--manifest-path",
        folder / "Cargo.toml",
        "--lib",
        "--release",
        "--locked",
        "--offline",
        "--features",
        "cpu-fast,mlp-plan",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    rows = list(map(json.loads, subprocess.check_output(command, env=env).splitlines()))
    [worker] = [
        Path(item["executable"])
        for item in rows
        if item.get("executable") and item["target"]["name"] == "arbolearn_burn"
    ]
    shutil.copy2(worker, folder / "worker")
    sources = inventory(rows, folder)
    if not discover and sources != (HERE / "rust.sha256").read_text():
        raise ValueError("different compiler input set")
    (folder / "inputs.sha256").write_text(sources)
    print("Source digest", hashlib.sha256(sources.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--discover", action="store_true", help="before the source freeze only"
    )
    args = parser.parse_args()
    build(args.directory.resolve(), args.discover)
