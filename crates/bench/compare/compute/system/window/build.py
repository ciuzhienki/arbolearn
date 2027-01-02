# usage: python3 -BS build.py DIRECTORY [--arch aarch64|x86_64]
"""Build the measured CPU test in an isolated copy of the Burn crate."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[5]
PREVIOUS = PARENT / "repetition"
sys.path.insert(1, str(PARENT))
import stage
from repetition import build as tooling

USAGE = "python3 -BS build.py DIRECTORY [--arch aarch64|x86_64]"
FILES = (
    "base.sha256",
    "protocol.md",
    "seeds.sha256",
    "mod.rs",
    "index.rs",
    "tests.rs",
    "build.py",
    "runner.py",
    "model.py",
    "panel.py",
    "review.py",
    "test_review.py",
)
PROGRAMS = {
    "runner": HERE / "runner.py",
    "validator": HERE / "panel.py",
    "model": HERE / "model.py",
    "sampler": PARENT / "replay.py",
    "collector": PARENT / "collect.py",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory():
    paths = {HERE / name for name in FILES}
    paths.update(PROGRAMS.values())
    paths.update(PARENT / name for name in ("stage.py", "cache.rs", "checkpoint.rs"))
    paths.update(PREVIOUS / name for name in ("fit.rs", "build.py"))
    return "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(ROOT)}\n" for p in sorted(paths)
    ).encode()


def base():
    return sha("".join(stage.inputs()).encode())


def registered():
    ids = inventory()
    if ids != (HERE / "source.sha256").read_bytes():
        raise ValueError("study source mismatch")
    if f"{base()}  inputs.sha256\n" != (HERE / "base.sha256").read_text():
        raise ValueError("Burn or kernel source changed")
    return ids


def inject(target):
    original = stage.prepare(target)
    folder = target / "bench/q_control/plan/cpu/compute"
    path = folder / "cache.rs"
    for name in ("inputs", "rows", "starts", "count"):
        stage.rewrite(path, f"\n    {name}: ", f"\n    pub(super) {name}: ")
    # Keep local offsets even when a restored cursor starts late in the replay.
    stage.rewrite(
        path,
        "pub(super) struct Index {",
        "pub(super) struct Index {\n    pub(super) begin: usize,",
    )
    stage.rewrite(
        path, "        Some(Self {", "        Some(Self {\n            begin: 0,"
    )
    stage.rewrite(
        path,
        "table.starts[state.position",
        "table.starts[state.position - table.begin",
        count=2,
    )
    stage.rewrite(
        folder / "problem.rs", "    fn model(self)", "    pub(crate) fn model(self)"
    )
    stage.rewrite(
        folder / "checkpoint.rs", "fn replay_digest(", "pub(super) fn replay_digest("
    )
    with (folder / "mod.rs").open("a") as stream:
        stream.write("\nmod window;\n")
    module = folder / "window"
    module.mkdir()
    for name in ("mod.rs", "index.rs", "tests.rs"):
        shutil.copyfile(HERE / name, module / name)
    code = (PREVIOUS / "fit.rs").read_text()
    regions = [
        ("#[derive(PartialEq)]", "fn timed("),
        ("fn actions(", "// Check the first over-capacity"),
        ("fn clock(", "#[test]"),
    ]
    (module / "shared.rs").write_text(
        "".join(code[code.index(s) : code.index(e)] for s, e in regions)
    )
    return original


def build(target, arch, ids, original):
    tooling.compiler(target)
    triple = arch + "-unknown-linux-gnu" + (".2.31" if arch == "x86_64" else "")
    flags = [
        "--release",
        "--offline",
        "--locked",
        "--features",
        "cpu-fast,mlp-plan",
        "--lib",
        "--no-run",
        "--message-format=json",
        "--target",
        triple,
    ]
    command = [
        "cargo-zigbuild",
        "test",
        "--manifest-path",
        target / "Cargo.toml",
        *flags,
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CARGO_PROFILE_")
        and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
        and not (k.startswith("CARGO_TARGET_") and k.endswith("_RUSTFLAGS"))
    }
    env["CARGO_INCREMENTAL"] = "0"
    result = subprocess.run(command, stdout=subprocess.PIPE, check=False, env=env)
    executables = []
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event["reason"] == "compiler-message":
            print(event["message"]["rendered"], file=sys.stderr)
        if event.get("executable") and event["target"]["name"] == "arbolearn_burn":
            executables.append(event["executable"])
    result.check_returncode()
    if len(executables) != 1:
        raise ValueError("expected one Burn test executable")
    shutil.copy(executables[0], target / "system-runner")
    cfg = tooling.finalize(target)
    for name, source in PROGRAMS.items():
        shutil.copyfile(source, target / source.name)
        cfg[name] = sha((target / source.name).read_bytes())
    for name in ("base.sha256", "seeds.sha256", "seeds.txt"):
        shutil.copyfile(HERE / name, target / name)
    if ids != registered():
        raise ValueError("study changed during build")
    cfg.update(
        arch=arch,
        source=original,
        profile="release",
        incremental=False,
        compiler_overrides=False,
        flags=flags,
        study=sha(ids),
        seeds=(target / "seeds.sha256").read_text().split()[0],
        rustc=stage.version("rustc"),
        cargo=stage.version("cargo"),
        cross=stage.version("cargo-zigbuild", "--version"),
        zig=stage.version("zig", "version"),
    )
    (target / "build.json").write_text(json.dumps(cfg, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arch", choices=("aarch64", "x86_64"))
    args = cli.parse_args()
    source = registered()
    fingerprint = inject(args.directory)
    if fingerprint != (HERE / "base.sha256").read_text().split()[0]:
        raise ValueError("staged source mismatch")
    (args.directory / "study.sha256").write_bytes(source)
    print(f"{sha(source)}  study.sha256")
    if args.arch:
        build(args.directory, args.arch, source, fingerprint)
