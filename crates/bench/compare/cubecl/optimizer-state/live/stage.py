"""Build one disposable tree with the isolated Burn optimizer candidate."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parents[1]
sys.path.insert(0, str(STUDIES / "workspace"))
sys.path.insert(0, str(STUDIES))
import replay_sources
from layouts.variants import VARIANTS, install
from prepare import CARGO, ROOT, apply, copy_tree, digest, restore_layout
from workspace.controls import TRAINING, check_controls, copy_controls

MODES = ("paired", "values", "trace", "solo")
TEST = Path("burn/bench/q_control/rolling/timing.rs")

# The layout and prediction studies have their own frozen source checks.
# This probe also accepts one later snapshot, including the split MLP weights
# and optional input slots. Check the overlays and every affected source.
GROUPS = Path("burn/bench/graph/groups.rs")
ARCHIVED = "eedcab434eb639fcb25e9bd17dd039192fbccb57aed0465d4f65c8b7f7089877"
RESTORE = (
    "workspace/layout-bench",
    "workspace/layout-src",
    "prediction-prefix/restore",
)
OVERLAYS = "3bd4570c84df741ec4049e60748a894ed4a98754b500343375364b7328b14bbf"
BEFORE = "55dfb21087bb1e7f97c4ee8556b628d029a5a6b76c57df32a31a90d6b920f409"
AFTER = "25d17136a1044571c282817c70afbd9a0ffd9ec8a0c6249e82960ccb80bf69e3"
SPLIT = "9086c3d1c508ec82d359a596649ee7a8b198a3154ded32b8da29bfeaeee96b5d"
COLUMN = replay_sources.COLUMN
COLUMN_SHA = replay_sources.COLUMN_SHA
MOVED_PROFILER = (
    "ea650d0fe9191337969a41d6c2c78df18d50df30c5aca5d1f4a2759df6afc2dc",
    "104bf140926e052fcea48b42fab1c95a697549c3ec2d440ec5e58cdf30aa7eef",
)


def snapshot(work):
    # Authenticate the patches before using their input file names.
    patches = [
        (STUDIES / f"{name}.patch").read_bytes()
        for name in (
            *RESTORE,
            "optimizer-state/live/live",
            "optimizer-state/live/groups",
        )
    ]
    if hashlib.sha256(b"\0".join(patches)).hexdigest() != OVERLAYS:
        raise ValueError("unexpected live replay overlay")
    files = {
        line.removeprefix(b"--- a/").decode("ascii")
        for patch in patches
        for line in patch.splitlines()
        if line.startswith(b"--- a/")
    }
    # Keep the prediction study's CubeCL check and include the new weights module.
    files.update(("burn/src/_cube.rs", "burn/src/_network/weights.rs"))
    result = hashlib.sha256()
    for name in sorted(files):
        path = work / name
        original = ROOT / name
        if path.is_symlink() or (
            path.exists() and original.exists() and path.samefile(original)
        ):
            raise ValueError(f"expected a copied replay source: {name}")
        value = digest(path) if path.exists() else "-"
        result.update(f"{value}  {name}\n".encode())
    return result.hexdigest()


def copy_source(work, *, cuda=True):
    probes = copy_tree(work)
    if digest(work / GROUPS) == ARCHIVED:
        restore_layout(work)
        if cuda:
            subprocess.run(
                ["bash", STUDIES / "prediction-prefix/restore.sh", work], check=True
            )
        return probes
    revision = snapshot(work)
    if revision == SPLIT:
        replay_sources.restore_columns(work)
        revision = snapshot(work)
    if revision != BEFORE:
        raise ValueError("unrecognized live replay source revision")
    if cuda:
        for patch in RESTORE:
            apply(work, str(STUDIES / patch))
        if snapshot(work) != AFTER:
            raise ValueError("live replay restoration failed")
    return probes


def apply_live(work):
    if digest(work / GROUPS) == ARCHIVED:
        apply(work, str(HERE / "live"))
        return
    if snapshot(work) != AFTER:
        raise ValueError("unexpected live replay inputs")
    # Keep the historical overlay byte-for-byte. Substitute just the file
    # whose dynamic inputs now differ from a bound immutable sequence.
    old = (HERE / "live.patch").read_bytes()
    begin = old.index(b"--- a/burn/bench/graph/groups.rs\n")
    end = old.index(b"--- a/burn/bench/graph/groups/banks.rs\n", begin)
    patch = old[:begin] + (HERE / "groups.patch").read_bytes() + old[end:]
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        cwd=work,
        input=patch,
        check=True,
    )


def install_rust(work, package, mode):
    subprocess.run(
        ["bash", HERE.parent / "verify.sh", package, work / "state", "--library-only"],
        check=True,
    )
    # Preserve the exact dependency graph, changing only the origin of burn-optim.
    lock = work / "burn/Cargo.lock"
    text = lock.read_text()
    header = 'name = "burn-optim"\nversion = "0.22.1"\n'
    dependency = (
        header
        + 'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
        + f'checksum = "{digest(package)}"\n'
    )
    if text.count(dependency) != 1:
        raise ValueError("expected one published burn-optim entry")
    lock.write_text(text.replace(dependency, header))
    apply_live(work)
    for path in (
        "burn/bench/graph/groups/banks/state.rs",
        "burn/bench/graph/groups/live.rs",
        "burn/bench/q_control/rolling/continuation.rs",
    ):
        dst = work / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as output:
            output.write((HERE / dst.name).read_bytes())
    files = ["timing.rs"]
    if mode in ("trace", "solo"):
        files.append("trace.rs")
    if mode == "solo":
        files.append("solo.rs")
    with (work / TEST).open("xb") as output:
        output.write(b"\n".join((HERE / name).read_bytes() for name in files))
    if mode == "paired":
        apply(work, str(HERE / "paired"))


def install_controls(work):
    copy_controls(work)
    # The profiler command moved into a helper after the original runs.
    profiles = ("control_profiling.py", "control_profile.py")
    if tuple(digest(work / TRAINING / name) for name in profiles) == MOVED_PROFILER:
        apply(work, str(HERE / "profiles"))
    check_controls(work)
    for name in ("live_jax", "trace", "intervene"):
        shutil.copyfile(HERE / f"{name}.py", work / f"{name}.py")
    shutil.copyfile(HERE / "live_jax.py", work / "solo_jax.py")
    shutil.copyfile(
        work / "bench/compare/training/control_jax.py", work / "gate_control.py"
    )
    for patch in ("runtime", "derivative"):
        apply(work, str(HERE / patch))


def stage(work, package, mode, layout="separate"):
    if layout not in VARIANTS or (mode != "solo" and layout != "separate"):
        raise ValueError("projection layouts require solo mode")
    work.mkdir()
    copy_source(work)
    install_rust(work, package, mode)
    install_controls(work)
    install(work, layout, apply)


def build(work):
    import json

    command = [
        "cargo",
        "test",
        *CARGO,
        "--lib",
        "--no-run",
        "--message-format=json",
        "--config",
        f"patch.crates-io.burn-optim.path='{work}/state/candidate'",
    ]
    result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, check=False)
    binaries = []
    for line in result.stdout.splitlines():
        obj = json.loads(line)
        if obj.get("executable"):
            binaries.append(obj["executable"])
        if obj.get("reason") == "compiler-message":
            print(obj["message"]["rendered"], file=sys.stderr)
    result.check_returncode()
    (binary,) = binaries
    shutil.copy2(binary, work / "worker")
    subprocess.run(
        [work / "worker", "dqn::rolling::", "_capture::groups::", "--test-threads=1"],
        cwd=work,
        check=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("package", type=Path, help="published burn-optim-0.22.1.crate")
    cli.add_argument("--mode", choices=MODES, default="solo")
    cli.add_argument("--layout", choices=VARIANTS, default="separate")
    cli.add_argument("--build", action="store_true")
    args = cli.parse_args()
    work = args.directory.resolve()
    stage(work, args.package.resolve(strict=True), args.mode, args.layout)
    if args.build:
        build(work)
