"""Generate the two examples and their joint CPU probe in a fresh directory."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from instrument import generate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
EXAMPLE = Path("crates/burn/examples")
INPUT = (
    "cb749ee0d01cd9d0ea3ac4c7ce1c468cc37edef5984c739da9833c421a5eecd6",
    "9f47387952072e46a203a38b656c8e50c21a1cfb838968ec6475808673b3b019",
    "73aad7e980abb819956995254353816484d969e850f6938c70ebc2b57edc94fa",
)
PROBE = (
    "6f89f9fc84c30d0a94c550983de18ab8a9d79c31d960a8763fb2c2dfebcf5397",
    "7d919f0e5f3c3eb8a206d35a27ec70449bf893b6cc92201fc27a73d8ce8a3925",
    "824e81686187e491d21ba259df080aa671563a74cfe982111b8a089a0c01d9ce",
)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def stage(work, root=ROOT):
    work.mkdir(parents=True)
    base = root / EXAMPLE
    example = base / "distill.rs"
    audit = base / "distill/audit.rs"
    patches = [
        root / f"crates/bench/measurements/{name}.patch" for name in ("labels", "noise")
    ]
    if tuple(map(sha, patches)) != (
        "8a6ceb6750ad6f456081df069f56b5a5aa0fd28dce12955812a5630fe7485186",
        "933208c2880c759f6e8668b89ecf9af1f5c19aa86dd4456280b0e771b8becb6f",
    ):
        raise ValueError("patch changed")
    if sha(audit) != "cb59fc7a565886270afa69d1aa79d8661d9e86ae89ad2d56b6312e0aa59dde45":
        raise ValueError("audit changed")
    initial = INPUT.index(sha(example))
    release = work / "release.rs"
    shutil.copyfile(example, release)
    flags = ["patch", "--batch", "--fuzz=0"]
    if initial < 2:
        subprocess.run([*flags, "-N", release, patches[initial]], check=True)
    if sha(release) != INPUT[2]:
        raise ValueError("release")
    for i, role in enumerate(("old", "new")):
        folder = work / role
        (folder / "distill").mkdir(parents=True)
        shutil.copyfile(audit, folder / "distill/audit.rs")
        dst = folder / "distill.rs"
        shutil.copyfile(release, dst)
        subprocess.run([*flags, "-R", dst, patches[i]], check=True)
        if sha(dst) != INPUT[i]:
            raise ValueError(role)
    adapter = (
        root / "crates/bench/compare/compute/parallel/runs/adapter.rs"
    ).read_text()
    shutil.copyfile(HERE / "observe.rs", work / "observe.rs")
    if (
        sha(work / "observe.rs")
        != "195b6cd37ed08a11669b433f8ca1e722b218ce3497db72b2f85c736eeffc0210"
    ):
        raise ValueError("observer changed")
    for arm, expected in zip("abr", PROBE, strict=True):
        generate(work, arm, adapter)
        if sha(work / arm / "distill.rs") != expected:
            raise ValueError(f"unexpected staged code for {arm}")


def dependencies():
    if (
        sha(ROOT / "crates/device/src/plan/repeated.rs")
        != "0fc8078b82e40370d129030f206e88ba36a8ae93947c9cfbcc838760713b8a04"
    ):
        raise ValueError(
            "restore the compute-labels CPU dispatch before counting solves"
        )
    cmd = [
        "cargo",
        "build",
        "--manifest-path",
        ROOT / "crates/burn/Cargo.toml",
        "--locked",
        "--offline",
        "--release",
        "--example",
        "distill",
        "--message-format=json-render-diagnostics",
    ]
    messages = subprocess.check_output(
        cmd, cwd=ROOT, env=os.environ | {"CARGO_INCREMENTAL": "0"}
    )
    libs, paths, native = {}, set(), set()
    for row in map(json.loads, messages.splitlines()):
        if row["reason"] == "build-script-executed":
            native.update(row["linked_paths"])
        if row["reason"] != "compiler-artifact":
            continue
        name = row["target"]["name"]
        if name == "arbolearn_burn" and set(row["features"]) != {
            "default",
            "search",
            "cpu",
        }:
            raise ValueError("need the default CPU backend")
        for file in map(Path, row["filenames"]):
            if file.suffix in (".rlib", ".so"):
                paths.add(file.parent)
            if file.suffix == ".rlib":
                libs[name] = file
    return [f"-Ldependency={p}" for p in sorted(paths)] + [
        f"-L{p}" for p in sorted(native)
    ], libs


def compile_workers(work):
    flags, libs = dependencies()
    flags += [
        "--edition=2024",
        "--crate-name=distill",
        "-Copt-level=3",
        "-Ccodegen-units=1",
        "-Cdebuginfo=0",
        "-Cdebug-assertions=no",
        "-Coverflow-checks=no",
        "-Cstrip=symbols",
        "-Dwarnings",
    ]
    for name in ("arbolearn", "arbolearn_burn", "arbolearn_device", "arbolearn_envs"):
        flags.append(f"--extern={name}={libs[name]}")
    for tag, file in (
        ("A", "old/distill.rs"),
        ("B", "new/distill.rs"),
        ("trace", "observe.rs"),
    ):
        if tag == "trace":
            flags.append(f"--extern=serde_json={libs['serde_json']}")
        subprocess.run(["rustc", *flags, work / file, "-o", work / tag], check=True)
        print(tag, sha(work / tag))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--stage-only", action="store_true")
    args = cli.parse_args()
    stage(args.work.resolve())
    if not args.stage_only:
        compile_workers(args.work.resolve())
