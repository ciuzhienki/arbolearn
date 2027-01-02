"""Recover the grouped replay inputs in a disposable copy before historical overlays."""

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from study import ROOT, digest

# Production path to the corresponding historical source. The two probes belonged to the experiment, outside the copied Burn tree.
MOVED = {
    "src/_capture/groups.rs": "bench/graph/groups.rs",
    "src/_capture/groups/banks.rs": "bench/graph/groups/banks.rs",
    "src/_capture/groups/banks/tests.rs": "bench/graph/groups/banks/tests.rs",
    "src/_capture/groups/column.rs": "bench/graph/groups/column.rs",
    "src/_capture/groups/sequence.rs": "bench/graph/groups/sequence.rs",
    "src/_adam/cube/rolling.rs": "bench/graph/groups/optimizer.rs",
    "src/_adam/bridge.rs": "published/bridge.rs",
    "src/_capture/groups/sequence/window.rs": "published/labelled/window.rs",
}
ADDED = {
    "src/_capture/groups/banks/state.rs",
    "src/planning/window.rs",
    "src/supervised/tests/window.rs",
}
PATCH = Path(__file__).with_suffix(".patch")
PATCH_SHA = "2315960128862680a9a87767031c097226f745bebc1c402f0b2cb2dd0178efc1"
# The guard comparison restores the separate gradient check before replay sources move back to the old paths. It uses project-relative file names.
GUARD = ROOT / "crates/bench/compare/training/supervised/controls/guard/separate.patch"
GUARD_SHA = "c6cc5cd48041a328ed1e59ce4349c23b5ee9c95cbee521c3ad04d5a332072d92"
MERGED = "b4ca44e081eb5400cdab4c40a25f12121dedab86142084940f128a55075414fe"
SEPARATE = "f1e3d9891cbb3f16322e61f74666efa07832e3312e40c90d1b11761d55b6670c"
INTERFACE_SHA = "17855c6f9b3d9559194e0fcc2ed02c2b7f2cc74c5499a26478d34e95cfff2cbc"
INTERFACE_CURRENT = "f852e86151c11fe67e740a73d224b32205e8aa98858d81a59241c7ac2ecde2dd"
INTERFACE_ARCHIVED = "5088b7482eda8a44efd6d38b694c2c4287ee89924610fe271c8ad7d1d8b20c76"
CE_SHA = "2b7dc6e1c93de0b084a9420a508bd6a5618790bbd74d9626e933e7a840064b66"
CE_CURRENT = "48468a4d88ea98a1bb68f97761dde9e5fd67e268f7a5018cea9342ba807daa9d"
CE_ARCHIVED = "24608d489f099c7935d76c6a989c45f4d0d9f684f95b706361c54f1f35c476fb"
CURRENT = "1fb38029d4626458436107cdf0c35a3ab03bbd0399e638dbdb254c4b28386f41"
RESTORED = "688a46c94e72e7e5b248f672ea1794c2c29ccbdf9b554a2d22664233fe5a21d3"
CLOCK_SHA = "4be8787cc5c8ae306827adc54d038c1a497079d34f4e38f2ee2dae8022d5c9bc"
CLOCK_CURRENT = "7d142fced30a529230e29cba8a09605fdf151458dc630853ce4270fafc462b5f"
CLOCK_ARCHIVED = "857cbf2c67fd626a37b3e95972670d249dafc325bca5c73ccc07b3ecb154baad"
RENAME_SHA = "e6b605cb60bee97aac910b1e10177107959aaafdb19efb411c41f8e2e45a38b1"
BATCH_SHA = "e678d8b6ec29f87dac3bfc0dc26c42b89c1c5a625ffbab362209260cb8b25c8d"
REFORMATTED = "66019f94d5cf07d9f9cc16c92451e194d27635cafcbbd628769219c3c780f276"
PRE_RENAME = "6bf6cf819b7a30a851352d4b78d8da3cdb8ff41ddbc24ac77f2a5c5ada7d84cb"


def copied_source(path):
    # Accept staged trees inside target/ but never edit checked-out sources.
    if (
        not path.is_file()
        or path.resolve() != path.absolute()
        or path.stat().st_nlink != 1
        or path.absolute().is_relative_to(ROOT / "burn/src")
        or path.absolute().is_relative_to(ROOT / "burn/bench")
    ):
        raise ValueError(f"expected a copied replay source: {path}")
    return path


def fingerprint(root, names):
    result = hashlib.sha256()
    for name in sorted(names):
        path = copied_source(root / name)
        result.update(f"{digest(path)}  {name}\n".encode())
    return result.hexdigest()


def checked_patch(patch, checksum):
    if hashlib.sha256(patch).hexdigest() != checksum:
        raise ValueError("unexpected replay restoration patch")
    # Read paths only from authenticated patches. Pure moves need no hunks.
    return patch, {
        line[6:].decode("ascii")
        for line in patch.splitlines()
        if line.startswith(b"--- a/")
    }


def guard_sections():
    # Undo the latest clock checks before applying earlier checkpoint edits.
    # Preserve each published section and check both ends of the restoration.
    data = GUARD.read_bytes()
    guard = data.index(b"--- a/burn/src/_adam/check.rs\n")
    api = data.index(b"--- a/burn/src/_checkpoint.rs\n", guard)
    ce = data.index(b"--- a/burn/src/supervised/heads.rs\n", api)
    return (
        (*checked_patch(data[guard:api], GUARD_SHA), MERGED, SEPARATE),
        (
            *checked_patch(data[api:ce], INTERFACE_SHA),
            INTERFACE_CURRENT,
            INTERFACE_ARCHIVED,
        ),
        (*checked_patch(data[ce:], CE_SHA), CE_CURRENT, CE_ARCHIVED),
        (*checked_patch(data[:guard], CLOCK_SHA), CLOCK_CURRENT, CLOCK_ARCHIVED),
    )


def apply_patch(root, patch):
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        cwd=root,
        input=patch,
        stdout=subprocess.PIPE,
        check=True,
    )


def restore_format(work):
    """Restore the historical imports, CUDA switches, checkpoints, and batches."""
    data, paths = checked_patch(
        PATCH.with_name("rename.patch").read_bytes(), RENAME_SHA
    )
    batch, inputs = checked_patch(
        PATCH.with_name("host-inputs.patch").read_bytes(), BATCH_SHA
    )
    paths |= inputs
    if fingerprint(work, paths) != REFORMATTED:
        raise ValueError("unrecognized renamed replay source revision")
    apply_patch(work, data + batch)
    if fingerprint(work, paths) != PRE_RENAME:
        raise ValueError("renamed replay restoration failed")


def restore_replay(work):
    """Keep the original copy intact until both source checks have passed."""
    root = work.resolve() / "burn"
    new = MOVED.keys() | ADDED
    if not any((root / f).exists() for f in new):
        return {}  # Existing historical layout. Its own checks still apply.
    if root.samefile(ROOT / "burn") or any(
        (root / f).exists() or (root / f).resolve() != root / f for f in MOVED.values()
    ):
        raise ValueError("expected an unmixed, disposable Burn copy")

    patch, changed = checked_patch(PATCH.read_bytes(), PATCH_SHA)
    sections = guard_sections()
    updates = {
        name.removeprefix("burn/") for _, names, _, _ in sections for name in names
    }
    in_place = changed.difference(MOVED.values())

    with tempfile.TemporaryDirectory(dir=work) as temp:
        tree = Path(temp).resolve()
        scratch = tree / "burn"
        for src in new | in_place | updates:
            dst = scratch / src
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(copied_source(root / src), dst)
        # Sections can touch the same file (for example, `supervised/tests/heads.rs`).
        # Undo the newest edits first and check all final digests together.
        for change, affected, current, _ in reversed(sections):
            if fingerprint(tree, affected) == current:
                apply_patch(tree, change)
        for _, affected, _, archived in sections:
            if fingerprint(tree, affected) != archived:
                raise ValueError("unrecognized production replay source revision")
        if fingerprint(scratch, new | in_place) != CURRENT:
            raise ValueError("unrecognized production replay source revision")

        for src, name in MOVED.items():
            dst = scratch / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            (scratch / src).replace(dst)
        # The public session precedes the small historical replay method.
        window = scratch / "published/labelled/window.rs"
        data = window.read_bytes()
        window.write_bytes(data[data.index(b"impl Groups<Mlp, ()> {") :])
        apply_patch(scratch, patch)
        names = changed.union(MOVED.values())
        if fingerprint(scratch, names) != RESTORED:
            raise ValueError("replay restoration failed")
        probes = {}
        for name in names | (updates - new):
            if name.startswith("published/"):
                probes[name.removeprefix("published/")] = (scratch / name).read_bytes()
            else:
                dst = root / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                (scratch / name).replace(dst)
        for name in new:
            src = root / name
            src.unlink()
            folder = src.parent
            while folder != root and not any(folder.iterdir()):
                folder.rmdir()
                folder = folder.parent
        return probes


# The workspace layouts predate both the shared DQN columns and the MLP weight module. The live replay overlays predate only the shared columns.
COLUMN = Path("burn/bench/graph/groups/column.rs")
COLUMN_SHA = "adec0dc744bd3b653247e840e9b5c2ef21cd46a3a6239b178ea804a9bf02cb8d"
WEIGHTS_SHA = "1d00b242f1f5d49dfb5a84311fdb536c4d9b76913c1f8fee6a35ce86fde50a97"


def restore_columns(work):
    """Reconstitute the DQN column file before the original layout patches."""
    shared = work / COLUMN
    if shared.is_symlink() or not shared.is_file() or digest(shared) != COLUMN_SHA:
        raise ValueError("unrecognized shared replay column")
    target = copied_source(work / "burn/bench/q_control/rolling/columns.rs")
    data = target.read_bytes()
    common = shared.read_bytes()
    target.write_bytes(
        data[: data.index(b"use crate::_capture")]
        + b"use crate::dqn::Rule;\nuse burn::tensor::{Float, kind::Basic};\n\n"
        + common[common.index(b"pub fn floats") :].replace(b"pub ", b"")
        + b"\n"
        + data[data.index(b"struct Continuation") :]
    )


def restore_split_layout(work):
    weights = work / "burn/src/_network/weights.rs"
    if weights.is_symlink() or not weights.is_file() or digest(weights) != WEIGHTS_SHA:
        raise ValueError("unrecognized MLP weight validation source")
    src = weights.read_bytes()
    methods = src[src.index(b"impl MlpWeights {") : src.index(b"\n    /// Keep")]
    module = copied_source(work / "burn/src/_network.rs")
    data = module.read_bytes().replace(b"mod weights;\n", b"")
    restore_columns(work)
    module.write_bytes(data.replace(b"impl Mlp {", methods + b"}\n\nimpl Mlp {", 1))
