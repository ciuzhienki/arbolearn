"""Restore the original paths in a disposable copy for existing readers and package builders."""

import contextlib
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

from .catalog import (
    CATALOG,
    MANIFEST,
    check_inventory,
    digest,
    regular,
    relative,
    require,
    select,
    studies,
)
from .layout import ROOT_FILES, restore_checks, source_files
from .policy import check
from .relocation import LAYOUT
from .storage import inspect, missing, verify_tree

# Both historical descriptions occur in the studies.
ORIGINAL = b"that combines machine learning and generalized Monte Carlo tree search for decision-making"
SHORTENED = b"combining machine learning and generalized Monte Carlo tree search to make decisions"

# Reproduce their exact bytes in isolated study copies. Never patch the checkout.
MEASURED = {
    Path(
        "Cargo.toml"
    ): "316537216aac440b567fd4356afdc09ee7d4164e3559e9aaf28647809e6c24ff",
    Path(
        "src/lib.rs"
    ): "8f94f2079c1f617d976d0d624bdf3b9f680ce51accb2277d8e9313f6fd4d42ba",
}


def measured_description(path, data):
    if hashlib.sha256(data).hexdigest() == MEASURED[path]:
        return data
    prior = data.replace(SHORTENED, ORIGINAL, 1)
    require(
        hashlib.sha256(prior).hexdigest() == MEASURED[path],
        f"{path} differs from the measured source beyond the description",
    )
    return prior


QUOTA = Path("src/search/_root/_quota.rs")
OPENING = Path("bench/compare/compute/width/opening/candidate.patch")
BEFORE = "b84fe9a2ef709bd02148710c699e570e6108ae37c96e56b5c57bfae563a2e55b"
AFTER = "3c169d4501249276f08f4568266014b752987fb43e5862e273f29f1a412f7e67"
PATCH = "324d84e49211a1b0cb0f4e1f729f1fd38b7b41b6ad0d9ad0021dcfde965d73fd"


class Revision(NamedTuple):
    """A change between measured library versions, restricted to known input bytes."""

    name: str
    patch: Path
    before: str
    after: str
    checksum: str
    added: tuple[Path, ...] = ()

    @property
    def marker(self):
        return CATALOG / f"{self.name}-code.sha256"


REVISIONS = (
    Revision(
        "inference",
        CATALOG / "inference.patch",
        "e6fcfb465aa21746531653e0bbca5983f436e259dc2ecc69838990272b3f84ee",
        "b8851ad079d743afecf721d2c79933ebfa4d114784fa9e1ff6d4f816eb977b2d",
        "db080ad94724e472fdd7d77ba1faa97a91241644879b569b853aa3023c575ac5",
    ),
    Revision(
        "constant",
        Path("bench/compare/compute/width/constant/candidate.patch"),
        "ac05df3784dd2bff27e5cd98d177f7b8061be41ff98aa74d496066af3abfbe65",
        "3098855970ec9951f46603d14457ba5bedd0296d488345984b72f42c13cc6e89",
        "3f5eec24ac399fa4875f5d13f8f0e8d4f32a045066a24e0288a039754abc60dd",
    ),
    Revision(
        "expectation",
        CATALOG / "expectation.patch",
        "9c714a95e356ac5df56b15dd59bc0bc238c2af5c4e7af019bd6963dd41a3dce9",
        "edc93ec9e4fd3edcb95f4cf0e8e65bdc968d855c6fa91306e02a3444efadad01",
        "1648cf2f6a1a1aa387f1accda78ebf6ee9aa9ce862f7606b3a51ae34cd1185a8",
    ),
    Revision(
        "menus",
        CATALOG / "legal.patch",
        "a581f452b568adb654af70d7695a7591d0003469975903a8e279f1da25046df4",
        "813e79c86527afaa466ad4122a644b2e1b000ae0743e8b974cda7fd0cc9c8500",
        "8074ecbac6bff860d294e5f5430b55cda72b263cd460061eeda7e46ca44c7b3b",
        (Path("crates/device/src/planner/decisions/menus.rs"),),
    ),
    Revision(
        "bounded",
        CATALOG / "bounded.patch",
        "5080f7f6dc5ac53ecdf14d4e64966d15e4622bf16d89b9050489082f92a76fe8",
        "ddcd09b54840d70fc86287d55bdd1879cab4bff835b2009013d92ffaf25bb8d4",
        "ccd702450e2b1f6fa7aa4dd66f020ac9bed7a282169a0e7daa2cc26a670ccba2",
        (Path("crates/device/src/forest/span.rs"),),
    ),
    Revision(
        "sum",
        CATALOG / "sum.patch",
        "b15f8a486086bf7d3f09e28ab9b38caf710cbb5ebc8c2ef1695c11570babcf67",
        "6cd87ac358489f0d98666c13014eaff0db095fdbae6028b96e310b582d448d14",
        "c157992412295d64d1156d0bc230f8389f929fa19edd3dcff1e69a36f2e941bb",
        (Path("src/search/_bounds/_sum_tests.rs"),),
    ),
    Revision(
        "owned",
        CATALOG / "owned.patch",
        "483911297840c26638aec662ba3cde6daea717c3b3157566d9a79359b39aa6c5",
        "eeabd77a231a07d4fd10597a9db5cf14fb2102cdd7f5b497145db8f5aeb14163",
        "f28e9562a62b96243001a3e95f8a78e9fbb3874c78cdfaa4861a26a1aa8f8bef",
    ),
    Revision(
        "labels",
        CATALOG / "labels.patch",
        "67792fd09be68702ca4b343943d746f486e6502d1b2889d0e9b5d84a69bca261",
        "c6ff85c819ab8aaa6af84cc72c4cfff0d05beee5f4f7239d2abd335ed6a4f48f",
        "8a6ceb6750ad6f456081df069f56b5a5aa0fd28dce12955812a5630fe7485186",
    ),
    Revision(
        "traces",
        CATALOG / "traces.patch",
        "a5fe99b204bb563c7227774d6666d412396380f493abb0a5d43d8daf64e58623",
        "a181627fcb01f32ce1809995a0718bb7291ffec720d61cdd465b7f815e5a1086",
        "6dd1947df7e57ec6dad5ef2cc60547a28b26934d58c926b24b8a9b6cfb126bb0",
    ),
    Revision(
        "magnitude",
        CATALOG / "magnitude.patch",
        "b257e8cb03eb6f528c5aad7672d4cf10a04067cfdc61ddc9ba3b9df67aced2c9",
        "cf11d494104baef08657a5efc6f7b7a53903b1b86d41a452be274fd2e839cc3c",
        "061c42445091418839377b88cf806cb9b029ccf06ba4efd01e1ef3a0060ce097",
    ),
    Revision(
        "teaching",
        CATALOG / "teaching.patch",
        "469980270af0c4251d9d2e7757aaff87b13ea0b7335c2d6cb01149e87fa7343d",
        "b0c6e198ef4c1e98f33ab9ac2f93634e005e78cf9a6d490c570809423c6c70a2",
        "a06b0ec563668ff08d11347aeed09ca009d7c9f092c8f8d1c0caeb1c98f3b52b",
    ),
    Revision(
        "projection",
        CATALOG / "projection.patch",
        "b0c6e198ef4c1e98f33ab9ac2f93634e005e78cf9a6d490c570809423c6c70a2",
        "23769978770d11f324fa0d5f0d00c3e3e957de479835f5f6ae77534aad72af81",
        "bcce7bdaf2b8914bb4e237def328df13cb2fb278ea6c8f47c00bfe49f1c48e37",
    ),
    Revision(
        "discoveries",
        CATALOG / "discoveries.patch",
        "66c934d9fa614d7e6b87944d18d2e99ee441015c1387fb2b631ac537a2780b06",
        "b5ee0e8339012b1d95b5a65cbc60631511ef6f12a53df3bda7155e1172ff8019",
        "d5c10f82585fce2518ad156b3069888fc91d4b78bf7c7c8bba7034c0b1c34502",
        (
            Path("src/rl/planning/_one_step/selected.rs"),
            Path("src/root/_posterior/tests.rs"),
            Path("src/root/_posterior.rs"),
        ),
    ),
    Revision(
        "spread",
        CATALOG / "spread.patch",
        "1c57e9745123cfc23a2a6cc311c6c1191606e46960c50b21b15e693ad73d71f0",
        "8b6be21a6a3bb36f3abb522ed63a7692c2433a3b45a860fb5e3fad2e2e698f29",
        "84b79c8ad9b1601088df6127d97b1b6223c8d7096905a241afcb60a1158b24a9",
        (Path("crates/device/src/kernel/rows.rs"),),
    ),
)


def apply_checked(tree, path, checksum, forward):
    """Use a known patch only on a disposable source copy."""
    change = regular(tree / path).read_bytes()
    require(hashlib.sha256(change).hexdigest() == checksum, f"changed patch {path}")
    subprocess.run(
        ["git", "apply", *([] if forward else ["--reverse"]), "-"],
        cwd=tree,
        input=change,
        check=True,
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "GIT_CEILING_DIRECTORIES": str(tree.resolve().parent),
        },
    )


def restore_halving(tree, *, optimized=False):
    """Apply or undo the verified optimization only in an isolated study tree."""
    want, other = (AFTER, BEFORE) if optimized else (BEFORE, AFTER)
    actual = digest(tree / QUOTA)
    if actual == want:
        return
    require(actual == other, f"unexpected revision of {QUOTA}")
    apply_checked(tree, OPENING, PATCH, optimized)
    require(digest(tree / QUOTA) == want, f"could not restore {QUOTA}")


def restore_revision(tree, change, *, forward, defer=False, selected=()):
    """Only apply a revision to known bytes. Two alternatives can share a file."""
    inventory = regular(tree / change.marker)
    require(digest(inventory) == change.after, f"changed {change.name} inventory")
    paths = [
        relative(line.split("  ", 1)[1]) for line in inventory.read_text().splitlines()
    ]

    def signature():
        # Allow missing modules only when the complete earlier signature matches.
        rows = "".join(
            f"{digest(tree / p)}  {p}\n"
            for p in paths
            if p not in change.added or (tree / p).exists() or (tree / p).is_symlink()
        )
        return hashlib.sha256(rows.encode()).hexdigest()

    old, new = change.before, change.after
    want, other = (new, old) if forward else (old, new)
    actual = signature()
    if actual != want:
        # Successive patches may cover the same ordered set of files. An exact match to another verified inventory recognizes an earlier checkout on export or a repeated request for the later study.
        if not forward and defer and actual != other:
            return any(r.before == actual and r.after == old for r in REVISIONS)
        if forward and any(r.before == new and r.after == actual for r in selected):
            return True
        require(actual == other, f"unexpected {change.name} sources")
        apply_checked(tree, change.patch, change.checksum, forward)
        require(signature() == want, f"could not restore {change.name} sources")
    return True


def copy_sources(root, target, groups, *, measured, restored=False, pre_split=False):
    from . import library

    original = paths = set(source_files(root, groups))
    historical = (measured or restored) and LAYOUT in paths
    files = None
    if pre_split:
        require(library.LISTING in paths and not historical, "need the split checkout")
    if (historical or pre_split) and library.LISTING in paths:
        paths, files = library.prepare(root, paths)
        library.write(root, target, files, keep_tests=pre_split)
    for path in sorted(paths):
        file = regular(root / path)
        copy = target / path
        copy.parent.mkdir(parents=True, exist_ok=True)
        if measured and not historical and path in MEASURED:
            copy.write_bytes(measured_description(path, file.read_bytes()))
        else:
            shutil.copy2(file, copy)
    # Reject mixed revisions if a collector changes the files or their list during the copy.
    require(
        original == set(source_files(root, groups)), "source list changed during copy"
    )
    for path in paths:
        if measured and not historical and path in MEASURED:
            expected = hashlib.sha256(
                measured_description(path, regular(root / path).read_bytes())
            ).hexdigest()
        else:
            expected = digest(root / path)
        require(
            digest(target / path) == expected, f"source changed during copy: {path}"
        )
    if historical:
        from .relocation import restore_sources
        from .samples import restore

        restore_sources(root, target, prior=files)
        restore(root, target)
        paths = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
        if measured:
            for path in MEASURED:
                file = target / path
                file.write_bytes(measured_description(path, file.read_bytes()))
    if measured:
        restore_checks(target, paths)
        if QUOTA in paths:
            restore_halving(target)
        # Bounded storage and the extreme-value fix change the same kernel.
        # Undo the matching variant before requiring the other base signature.
        pending = []
        for change in reversed(REVISIONS):
            if change.marker in paths and not restore_revision(
                target, change, forward=False, defer=True
            ):
                pending.append(change)
        for change in pending:
            restore_revision(target, change, forward=False)
        inventories = {
            relative(group["source"]["inventory"])
            for group in groups
            if group["id"].startswith("compute-")
        }
        for inventory in inventories:
            verify_inventory(target, inventory)
        print(
            "Using the measured library revision in the study copy",
            file=sys.stderr,
        )


STUDENT = Path("bench/compare/compute/parallel/gradients/student/rust.sha256")


def study_revision(tree, files):
    """Match the collector, including studies run between two library revisions."""
    revised = CATALOG / "description.sha256"
    if STUDENT in files:
        # This collector fingerprints the 496 paths read by Cargo directly.
        # Restore the corresponding revisions, then check the full receipt.
        files = files | {revised, OPENING, CATALOG / "opening-code.sha256"}
        for change in REVISIONS:
            if change.name in {
                "inference",
                "constant",
                "expectation",
                "menus",
                "sum",
                "owned",
            }:
                files.update((change.marker, change.patch))
    if revised in files:
        for path in MEASURED:
            source = regular(tree / path)
            source.write_bytes(source.read_bytes().replace(ORIGINAL, SHORTENED, 1))
        require(
            verify_inventory(tree, revised) == MEASURED.keys(),
            "wrong set of revised sources",
        )
    opening = CATALOG / "opening-code.sha256"
    if opening in files:
        require(OPENING in files, "missing opening patch in study inventory")
        restore_halving(tree, optimized=True)
        require(verify_inventory(tree, opening) == {QUOTA}, "wrong opening inputs")
    selected = [r for r in REVISIONS if r.marker in files]
    for change in selected:
        require(
            change.patch in files, f"missing {change.name} patch in study inventory"
        )
        for parent in REVISIONS:
            if parent.after == change.before:
                require(
                    parent in selected,
                    f"missing {parent.name} revision for {change.name}",
                )
        restore_revision(tree, change, forward=True, selected=selected)
    if STUDENT in files:
        verify_inventory(tree, STUDENT)


def export_sources(
    root, groups, target, *, current=False, study=None, legacy=False, pre_split=False
):
    """Reproduce prior inputs or fingerprint the current sources for a new experiment."""
    require(
        not target.exists() and not target.is_symlink(),
        f"choose a new directory for {target}",
    )
    if study is not None:
        require(not current, "cannot choose both current and historical sources")
        (group,) = select({item["id"]: item for item in groups}, [study])
        require(study.startswith("compute-"), "choose a compute dataset")
    check(root, quiet=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        snapshot = Path(work) / "snapshot"
        snapshot.mkdir()
        copy_sources(
            root,
            snapshot,
            groups,
            measured=not (current or legacy or pre_split),
            restored=legacy,
            pre_split=pre_split,
        )
        if study is not None:
            inventory = relative(group["source"]["inventory"])
            study_revision(snapshot, verify_inventory(snapshot, inventory))
        if current:
            listing = snapshot / "SOURCES.sha256"
            inputs = sorted(p for p in snapshot.rglob("*") if p.is_file())
            with listing.open("x", encoding="utf-8", newline="\n") as stream:
                for path in inputs:
                    name = path.relative_to(snapshot).as_posix()
                    stream.write(f"{digest(path)}  {name}\n")
            verify_inventory(snapshot, listing.name)
        snapshot.rename(target)


def verify_inventory(root, inventory):
    """Check all listed inputs, including those outside a collector's own directory."""
    return check_inventory(
        inventory,
        regular(root / inventory).read_text(),
        lambda path: digest(root / path),
        root_files=ROOT_FILES,
    )


def verify_package(root):
    """Check all distributed files and reject a partial inventory in a checkout."""
    require(not (root / ".git").exists(), "unexpected FILES.sha256 in a Git checkout")
    checked = verify_inventory(root, "FILES.sha256")
    require(
        MANIFEST in checked,
        "package inventory missing from FILES.sha256",
    )
    for folder, dirs, names in os.walk(root):
        path = Path(folder)
        for name in dirs:
            require(not (path / name).is_symlink(), f"unexpected package link {name}")
        if "target" in dirs and (path / "Cargo.toml").relative_to(root) in checked:
            dirs.remove("target")  # Local Cargo output from an earlier review.
        for name in names:
            item = (path / name).relative_to(root)
            require(
                item == Path("FILES.sha256") or item in checked,
                f"unlisted package file {item}",
            )


@contextlib.contextmanager
def study_sources(root, groups):
    """Yield the source tree, and whether it still needs the cached records."""
    if (root / "FILES.sha256").is_file():
        verify_package(root)
        verify_tree(root, groups)
        yield root, False
        return

    missing(groups)
    check(root, quiet=True)
    scratch = root / "archives/lab"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="review-", dir=scratch) as temporary:
        target = Path(temporary)
        # New collectors use the checkout layout, including when no historical test data or pre-move source history is available.
        current_study = all(
            group["source"]["inventory"].startswith("crates/bench/") for group in groups
        )
        measured = not current_study and any(
            group["id"].startswith("compute-") for group in groups
        )
        copy_sources(
            root,
            target,
            groups,
            measured=measured,
            restored=not current_study,
        )
        yield target, True


@contextlib.contextmanager
def prepared(root, groups):
    groups = studies(groups)
    require(groups, "the selection holds no study")
    with study_sources(root, groups) as (target, stored):
        if stored:
            for group in groups:
                inspect(group, target)
        yield target


def run(root, groups, command):
    if command[:1] == ["--"]:
        command = command[1:]
    require(command, "supply a command after --")
    with prepared(root, groups) as tree:
        # Examples embed `CARGO_MANIFEST_DIR`. Share libraries only within one review to avoid reading another extraction's panels.
        parent = Path(os.environ.get("CARGO_TARGET_DIR") or tree / "target").resolve()
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="review-", dir=parent) as build:
            env = dict(
                os.environ,
                ARBOLEARN_REVIEW_TREE=str(tree.resolve()),
                CARGO_NET_OFFLINE="true",
                CARGO_TARGET_DIR=build,
                GIT_CEILING_DIRECTORIES=str(tree.resolve().parent),
            )
            return subprocess.run(command, cwd=tree, env=env, check=False).returncode
