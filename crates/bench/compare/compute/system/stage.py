# usage: python3 -BS stage.py DIRECTORY [--build | --arm]
"""Prepare an isolated Burn test build. Leave production sources unchanged."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BURN = ROOT / "crates/burn"
AVERAGE = HERE.parent / "history/average.rs"
CONTROL = BURN / "bench/q_control"


def rewrite(path, old, new, count=1):
    text = path.read_text()
    if text.count(old) != count:
        raise ValueError(f"unexpected source in {path.name}")
    path.write_text(text.replace(old, new))


def inputs():
    # Include every crate supplying compiled library code, even when its own tests are disabled.
    paths = {AVERAGE, HERE / "stage.py", BURN / "Cargo.lock", CONTROL / "problem.rs"}
    paths.update(
        HERE / name
        for name in ("collect.py", "protocol.md", "protocol.sha256", "seeds.sha256")
    )
    paths.update(HERE.glob("*.rs"))
    paths.update((BURN / "bench").rglob("*"))
    for name in (
        ".",
        "crates/burn",
        "crates/device",
        "crates/envs",
        "crates/validation",
    ):
        crate = ROOT / name
        paths.add(crate / "Cargo.toml")
        paths.update((crate / "src").rglob("*"))
    for path in sorted(paths):
        if path.is_symlink():
            raise ValueError("unexpected source link")
        if path.is_file():
            yield f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n"


def prepare(target):
    original = "".join(inputs()).encode()
    target.mkdir(parents=True, exist_ok=False)
    manifest = target / "Cargo.toml"
    shutil.copyfile(BURN / "Cargo.toml", manifest)
    shutil.copyfile(BURN / "Cargo.lock", target / "Cargo.lock")
    for component in ("src", "bench"):
        shutil.copytree(BURN / component, target / component)
    for old in ("../..", "../envs", "../device", "../validation"):
        new = os.path.relpath((BURN / old).resolve(), target)
        if '"' in new or "\\" in new or "\n" in new:
            raise ValueError("unsupported directory name")
        rewrite(
            manifest,
            f'path = "{old}"',
            f'path = "{new}"',
            2 if old == "../device" else 1,
        )

    # The sibling test module needs to save and load the existing two Adam moments and clock.
    fit = target / "src/_matrix/fit.rs"
    for field in ("first: Vec<f32>", "second: Vec<f32>", "updates: usize"):
        rewrite(fit, f"    {field},", f"    pub(crate) {field},")
    cpu = target / "bench/q_control/plan/cpu"
    with (cpu / "decision.rs").open("a") as output:
        output.write('\n#[cfg(test)]\n#[path = "compute/mod.rs"]\nmod compute;\n')
    module = cpu / "compute"
    module.mkdir()
    for source in [AVERAGE, *HERE.glob("*.rs"), CONTROL / "problem.rs"]:
        if (module / source.name).exists():
            raise ValueError("duplicate test module")
        shutil.copyfile(source, module / source.name)

    # Import the same data generator inside its owning crate. Exclude the unrelated example driver.
    problem = module / "problem.rs"
    rewrite(problem, "use arbolearn_burn::", "use crate::", 2)
    rewrite(
        problem,
        '#[cfg(feature = "cpu")]\n#[path = "study.rs"]\npub(super) mod study;\n',
        "",
    )
    if original != "".join(inputs()).encode():
        raise ValueError("source changed during staging")
    (target / "inputs.sha256").write_bytes(original)
    fingerprint = hashlib.sha256(original).hexdigest()
    print(f"{fingerprint}  inputs.sha256")
    return fingerprint


def version(program, option="-V"):
    return subprocess.check_output([program, option], text=True).strip()


def build(target, arm, fingerprint):
    flags = [
        "--release",
        "--offline",
        "--locked",
        "--features",
        "cpu-fast,mlp-plan",
        "--lib",
        "--no-run",
        "--message-format=json",
    ]
    cargo = "cargo-zigbuild" if arm else "cargo"
    if arm:
        flags += ["--target", "aarch64-unknown-linux-gnu"]
    command = [cargo, "test", "--manifest-path", target / "Cargo.toml", *flags]
    # Keep the release profile fixed and exclude unrelated personal compiler flags from the report.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("CARGO_PROFILE_")
        and name
        not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
        and not (name.startswith("CARGO_TARGET_") and name.endswith("_RUSTFLAGS"))
    }
    env["CARGO_INCREMENTAL"] = "0"
    result = subprocess.run(command, stdout=subprocess.PIPE, check=False, env=env)
    binary = None
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event["reason"] == "compiler-message":
            print(event["message"]["rendered"], file=sys.stderr)
        if (
            event["reason"] == "compiler-artifact"
            and event.get("executable")
            and event["target"]["name"] == "arbolearn_burn"
        ):
            binary = Path(event["executable"])
    result.check_returncode()
    if not binary:
        raise ValueError("missing Burn test executable")
    if fingerprint != hashlib.sha256("".join(inputs()).encode()).hexdigest():
        raise ValueError("source changed during build")
    output = target / "system-runner"
    shutil.copy(binary, output)
    shutil.copyfile(HERE / "collect.py", target / "collect.py")
    config = {
        "arch": "aarch64" if arm else platform.machine(),
        "source": fingerprint,
        "profile": "release",
        "incremental": False,
        "compiler_overrides": False,
        "binary": hashlib.sha256(output.read_bytes()).hexdigest(),
        "collector": hashlib.sha256((target / "collect.py").read_bytes()).hexdigest(),
        "seeds": (HERE / "seeds.sha256").read_text().split()[0],
        "rustc": version("rustc"),
        "cargo": version("cargo"),
        "flags": flags,
        "cross": version("cargo-zigbuild", "--version") if arm else None,
        "zig": version("zig", "version") if arm else None,
    }
    (target / "build.json").write_text(json.dumps(config, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, usage="python3 -BS stage.py DIRECTORY [--build | --arm]"
    )
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true")
    group.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    source = prepare(args.directory)
    if args.build or args.arm:
        build(args.directory, args.arm, source)
