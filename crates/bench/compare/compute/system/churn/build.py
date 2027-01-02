# usage: python3 -BS build.py DIRECTORY [--build | --arm]
"""Stage a separate build of the CPU study without editing library sources."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[5]
PREVIOUS = PARENT / "repetition"
sys.path.insert(1, str(PARENT))
import stage

USAGE = "python3 -BS build.py DIRECTORY [--build | --arm]"
FILES = (
    "base.sha256",
    "protocol.md",
    "seeds.sha256",
    "mod.rs",
    "reuse.rs",
    "tests.rs",
    "build.py",
    "runner.py",
    "model.py",
    "panel.py",
    "review.py",
    "test_review.py",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def inventory():
    paths = [HERE / name for name in FILES]
    paths.extend(
        PARENT / name
        for name in ("stage.py", "collect.py", "cache.rs", "checkpoint.rs", "replay.py")
    )
    paths.extend(PREVIOUS / name for name in ("fit.rs", "build.py"))
    return "".join(
        f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths)
    ).encode()


def previous():
    spec = importlib.util.spec_from_file_location(
        "repetition_build", PREVIOUS / "build.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def base():
    return sha("".join(stage.inputs()).encode())


def registered():
    identifiers = inventory()
    if identifiers != (HERE / "source.sha256").read_bytes():
        raise ValueError("source registration mismatch")
    if f"{base()}  inputs.sha256\n" != (HERE / "base.sha256").read_text():
        raise ValueError("CPU study inputs changed")
    return identifiers


def inject(target):
    original = stage.prepare(target)
    folder = target / "bench/q_control/plan/cpu/compute"
    # The runner assembles the same private index with a shorter lifetime.
    for field in ("inputs", "rows", "starts", "count"):
        stage.rewrite(
            folder / "cache.rs", f"\n    {field}: ", f"\n    pub(super) {field}: "
        )
    stage.rewrite(
        folder / "checkpoint.rs", "fn replay_digest(", "pub(super) fn replay_digest("
    )
    with (folder / "mod.rs").open("a") as stream:
        stream.write("\nmod churn;\n")
    module = folder / "churn"
    module.mkdir()
    for name in ("mod.rs", "reuse.rs", "tests.rs"):
        shutil.copyfile(HERE / name, module / name)
    code = (PREVIOUS / "fit.rs").read_text()
    # Share the frozen filters and checks without running the earlier study.
    parts = [
        ("type Sample", "fn timed("),
        ("fn actions(", "// Check the first over-capacity"),
        ("fn clock(", "#[test]"),
    ]
    shared = "".join(code[code.index(start) : code.index(end)] for start, end in parts)
    # Use the stable array iterator for the fixed sweep size on recent compilers.
    shared = shared.replace("rows.chunks_exact(44)", "rows.as_chunks::<44>().0.iter()")
    (module / "shared.rs").write_text(shared)
    return original


def build(target, arm, identifiers, original):
    tooling = previous()
    tooling.compiler(target)
    stage.build(target, arm, original)
    path = target / "build.json"
    cfg = json.loads(path.read_bytes())
    cfg.update(tooling.finalize(target))
    for name, source in (
        ("runner", HERE / "runner.py"),
        ("validator", HERE / "panel.py"),
        ("model", HERE / "model.py"),
        ("sampler", PARENT / "replay.py"),
    ):
        shutil.copyfile(source, target / source.name)
        cfg[name] = digest(target / source.name)
    for name in ("base.sha256", "seeds.sha256"):
        shutil.copyfile(HERE / name, target / name)
    if identifiers != registered():
        raise ValueError("source drift during build")
    cfg.update(
        study=sha(identifiers),
        seeds=(HERE / "seeds.sha256").read_text().split()[0],
    )
    path.write_text(json.dumps(cfg, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--arm", action="store_true")
    args = cli.parse_args()
    ids = registered()
    fingerprint = inject(args.directory)
    if fingerprint != (HERE / "base.sha256").read_text().split()[0]:
        raise ValueError("staged source mismatch")
    (args.directory / "study.sha256").write_bytes(ids)
    print(f"{sha(ids)}  study.sha256")
    if args.arm or args.build:
        build(args.directory, args.arm, ids, fingerprint)
