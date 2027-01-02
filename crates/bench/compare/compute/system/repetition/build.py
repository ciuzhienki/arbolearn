# usage: python3 -BS build.py DIRECTORY [--build | --arm]
"""Extend a verified system study in a disposable Burn crate."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(1, str(PARENT))
import stage

USAGE = "python3 -BS build.py DIRECTORY [--build | --arm]"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    names = [
        PARENT / name
        for name in ("build.sha256", "collect.py", "replay.py", "stage.py", "cache.rs")
    ]
    names.extend(
        HERE / name
        for name in (
            "build.py",
            "fit.rs",
            "panel.py",
            "protocol.md",
            "runner.py",
            "review.py",
            "seeds.sha256",
            "test_review.py",
        )
    )
    return "".join(
        f"{digest(path)}  {path.relative_to(PARENT)}\n" for path in sorted(names)
    ).encode()


def inject(target):
    original = stage.prepare(target)
    if original != (PARENT / "build.sha256").read_text().split()[0]:
        raise ValueError("use the verified copy from scripts/measurements.py sources")
    folder = target / "bench/q_control/plan/cpu/compute"
    # The old cache is unchanged. Derive its matched control by replacing just
    # the reuse check, target computation and shadow copy with one unconditional projection.
    path = folder / "cache.rs"
    source = path.read_text()
    step = source[source.index("pub(super) fn step(") :]
    head = step.index("    if !cache\n        .previous")
    tail = step.index("    evaluate(\n        shape,\n        weights,", head)
    compute = """
    evaluate(
        shape,
        &state.target,
        &table.inputs,
        &mut cache.hidden,
        &mut cache.target,
    );
    cache.refreshes += 1;
"""
    fresh = (step[:head] + compute + step[tail:]).replace("fn step(", "fn fresh(", 1)
    path.write_text(source + "\n" + fresh)
    stage.rewrite(
        folder / "checkpoint.rs", "fn replay_digest(", "pub(super) fn replay_digest("
    )
    shutil.copyfile(HERE / "fit.rs", folder / "repetition.rs")
    with (folder / "mod.rs").open("a") as stream:
        stream.write("\nmod repetition;\n")
    return original


def compiler(target):
    """Reject implicit build settings and save the actual test rustc command locally."""
    root = Path.cwd()
    cargo = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    for folder in [cargo, *(p / ".cargo" for p in [root, *root.parents])]:
        for name in ("config", "config.toml"):
            path = folder / name
            if path.exists() and tomllib.loads(path.read_text()):
                raise ValueError("use an empty Cargo configuration")
    for name in (
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    ):
        if os.environ.get(name):
            raise ValueError(f"remove compiler override {name}")
    wrapper = target.resolve() / "trace-compiler"
    wrapper.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
if "--test" in args and "arbolearn_burn" in args:
    path = Path(__file__).with_name("compiler.json")
    with path.open("x") as trace:
        json.dump([a.replace(str(Path.home()), "$HOME") for a in args], trace)
os.execvp(args[0], args)
"""
    )
    wrapper.chmod(0o700)
    os.environ["RUSTC_WORKSPACE_WRAPPER"] = str(wrapper)


def finalize(target):
    path = target / "compiler.json"
    args = json.loads(path.read_bytes())
    if "--test" not in args or "opt-level=3" not in args:
        raise ValueError("missing optimized test invocation")
    switches = [args[i + 1] for i, a in enumerate(args) if a == "-C"]
    if any(
        a.startswith(("target-cpu=", "target-feature=", "incremental="))
        for a in switches
    ):
        raise ValueError("nonstandard target or profile")
    # The runner embeds local home paths in panic diagnostics, including dependencies
    # already in Cargo's cache. Keep the byte length and all code offsets fixed.
    binary = target / "system-runner"
    data = binary.read_bytes()
    home = os.fsencode(Path.home()) + b"/"
    if len(home) < 6:
        raise ValueError("unsupported path")
    sanitized = data.replace(home, b"/" + b"x" * (len(home) - 2) + b"/")
    if home in sanitized or len(data) != len(sanitized):
        raise ValueError("path removal")
    binary.write_bytes(sanitized)
    return {
        "binary": digest(binary),
        "compiler_trace": digest(path),
        "opt_level": 3,
        "home_paths_removed": True,
        "cargo_config": "empty",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--arm", action="store_true")
    args = cli.parse_args()
    target = args.directory
    registered = inventory()
    if registered != (HERE / "sources.sha256").read_bytes():
        raise ValueError("study source changed since registration")
    source = hashlib.sha256(registered).hexdigest()
    original = inject(target)
    (target / "study.sha256").write_bytes(registered)
    print(f"{source}  study.sha256")
    if args.arm or args.build:
        compiler(target)
        stage.build(target, args.arm, original)
        config = target / "build.json"
        info = json.loads(config.read_bytes())
        info.update(finalize(target))
        if inventory() != registered:
            raise ValueError("study changed during build")
        shutil.copyfile(HERE / "runner.py", target / "runner.py")
        shutil.copyfile(HERE / "panel.py", target / "panel.py")
        shutil.copyfile(PARENT / "replay.py", target / "replay.py")
        info.update(
            study=source,
            runner=digest(target / "runner.py"),
            validator=digest(target / "panel.py"),
            sampler=digest(target / "replay.py"),
            seeds=(HERE / "seeds.sha256").read_text().split()[0],
        )
        config.write_text(json.dumps(info, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
