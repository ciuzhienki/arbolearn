"""Recover the recorded locations of checks before verifying a study copy."""

from pathlib import Path

from .catalog import RETAINED, regular, relative, require
from .policy import working

# These checks moved together after the study. Recreate the recorded layout only in a disposable copy. Keep both the files and their original hashes.
CONDITIONING = Path("bench/compare/compute/parallel/conditioning")
CHECKS = (
    "test_binding.py",
    "test_inference.py",
    "test_value.py",
    "exploration.py",
    "exploration.tsv",
    "exceptions.py",
)


def restore_checks(target, paths):
    moved = [CONDITIONING / "checks" / name for name in CHECKS]
    if not paths.intersection(moved):
        return
    for path in moved:
        original = CONDITIONING / path.name
        require(path in paths and original not in paths, "mixed conditioning checks")
    for path in moved:
        (target / path).rename(target / CONDITIONING / path.name)
    # A leftover empty suite makes `unittest` discovery exit with status 5.
    directory = target / CONDITIONING / "checks"
    if not any(directory.iterdir()):
        directory.rmdir()
    retained = (
        RETAINED if RETAINED in paths else Path("bench/measurements/retained.tsv")
    )
    if retained in paths:
        declaration = regular(target / retained)
        current = f"{CONDITIONING}/checks/exploration.tsv\t"
        old = f"{CONDITIONING}/exploration.tsv\t"
        text = declaration.read_text()
        require(
            text.count(current) == 1 and old not in text, "wrong screen declaration"
        )
        declaration.write_text(text.replace(current, old))


# The experiment programs need the crate workspaces, entry points, and documentation.
ROOT_FILES = {
    ".clippy.toml",
    ".rustfmt.toml",
    "Cargo.toml",
    "Cargo.lock",
    "README.md",
    "LICENSE.txt",
}
FOLDERS = {
    "bench",
    "crates",
    "data",
    "docs",
    "examples",
    "python",
    "research",
    "scripts",
    "src",
    "tests",
}


def source_files(root, groups):
    records = {relative(item["path"]) for group in groups for item in group["files"]}
    for path, _ in working(root):
        if path.parts[0] in FOLDERS | ROOT_FILES and path not in records:
            yield path
