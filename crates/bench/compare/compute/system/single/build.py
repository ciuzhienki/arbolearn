# usage: python3 -BS build.py DIRECTORY [--arch aarch64|x86_64]
"""Instrument a private Inventory test build for a single numerical comparison."""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from guarded import build as guarded
from window import build as prior

USAGE = "python3 -BS build.py DIRECTORY [--arch aarch64|x86_64]"


def inventory():
    paths = [
        HERE / n
        for n in (
            "protocol.md",
            "build.py",
            "single.rs",
            "screen.py",
            "runner.py",
            "seeds.sha256",
        )
    ]
    paths.append(guarded.HERE / "source.sha256")
    lines = [
        f"{prior.sha(p.read_bytes())}  {p.relative_to(prior.ROOT)}\n" for p in paths
    ]
    return "".join(
        sorted(
            [*guarded.inventory().decode().splitlines(True), *lines],
            key=lambda s: s[66:],
        )
    ).encode()


def registered(sources=True):
    if sources:
        guarded.registered()
    ids = inventory()
    if ids != (HERE / "source.sha256").read_bytes():
        raise ValueError("changed study files")
    if (
        f"{prior.sha((HERE / 'seeds.txt').read_bytes())}  seeds.txt\n"
        != (HERE / "seeds.sha256").read_text()
    ):
        raise ValueError("changed cases")
    return ids


def inject(target):
    original = guarded.inject(target)
    module = target / "bench/q_control/plan/cpu/compute/window"
    rewrite = prior.stage.rewrite
    rewrite(module / "index.rs", "\nfn table(", "\npub(super) fn table(")
    rewrite(module / "mod.rs", "mod safety;", "mod safety;\nmod single;")
    shutil.copyfile(HERE / "seeds.txt", module / "single.txt")
    shutil.copyfile(HERE / "single.rs", module / "single.rs")
    return original


def build(target, arch, ids, source):
    prior.build(target, arch, prior.registered(), source)
    cfg = json.loads((target / "build.json").read_bytes())
    keys = (
        "arch",
        "binary",
        "cargo",
        "compiler_trace",
        "cross",
        "flags",
        "rustc",
        "source",
        "zig",
    )
    measured = {k: cfg[k] for k in keys}
    if ids != registered():
        raise ValueError("changed build")
    measured["study"] = prior.sha(ids)
    measured["seeds"] = prior.sha((HERE / "seeds.txt").read_bytes())
    (target / "single.json").write_text(json.dumps(measured, sort_keys=True) + "\n")
    shutil.copyfile(HERE / "runner.py", target / "diagnose.py")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arch", choices=("aarch64", "x86_64"))
    args = cli.parse_args()
    source = registered()
    fingerprint = inject(args.directory)
    if fingerprint != (prior.HERE / "base.sha256").read_text().split()[0]:
        raise ValueError("staged source mismatch")
    (args.directory / "study.sha256").write_bytes(source)
    print(f"{prior.sha(source)}  study.sha256")
    if args.arch:
        build(args.directory, args.arch, source, fingerprint)
