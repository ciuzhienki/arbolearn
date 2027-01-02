"""Inventory regular files on the checkout volume without opening their contents."""

import math
import os
import shutil
import stat
import subprocess
from pathlib import Path

from .catalog import require

FOLDERS = {
    Path("archives/lab/data"): "cache",
    Path("archives/lab"): "lab",
    Path("dist"): "dist",
    Path(".git"): "git",
}


def category(path, entries, parent):
    if path in FOLDERS:
        return FOLDERS[path]
    if parent in ("cargo_target", "virtualenv", "git", "cache"):
        return parent
    names = {entry.name for entry in entries}
    if path.name == ".venv" or "pyvenv.cfg" in names:
        return "virtualenv"
    if (
        path.name == "target"
        or ".rustc_info.json" in names
        or ("CACHEDIR.TAG" in names and names.intersection({"debug", "release", "doc"}))
    ):
        return "cargo_target"
    return parent


def extents(root):
    """Count overlapping shared extents once. These bytes do not predict space freed."""
    result = subprocess.run(
        ["btrfs", "filesystem", "du", "--raw", "-s", "."],
        cwd=root,
        env=dict(os.environ, LC_ALL="C"),
        capture_output=True,
        text=True,
        check=False,
    )
    rows = result.stdout.splitlines()
    require(
        result.returncode == 0 and not result.stderr and len(rows) == 2,
        "btrfs filesystem du failed or returned an incomplete report",
    )
    total, exclusive, shared, path = rows[1].split()
    require(
        path == "." and (total + exclusive + shared).isdigit(), "invalid btrfs report"
    )
    return {
        "total_bytes": int(total),
        "exclusive_bytes": int(exclusive),
        "set_shared_bytes": int(shared),
        "unique_extent_bytes": int(exclusive) + int(shared),
    }


def space(root, *, min_free_gib=0, btrfs=False):
    required = min_free_gib * 2**30
    require(
        math.isfinite(required) and required >= 0,
        "expected a nonnegative free space threshold",
    )
    base = root.stat(follow_symlinks=False)
    require(stat.S_ISDIR(base.st_mode), "expected a checkout directory")
    allocated = hasattr(base, "st_blocks")
    categories = {
        key: {
            "files": 0,
            "logical_bytes": 0,
            "allocated_bytes": 0 if allocated else None,
        }
        for key in (*FOLDERS.values(), "cargo_target", "virtualenv", "other")
    }
    skipped = {"symlinks": 0, "mounts": 0, "hardlinks": 0, "special": 0}
    error_count, errors = 0, []

    def error(path, exc):
        nonlocal error_count
        error_count += 1
        if len(errors) < 10:
            message = str(exc)
            if isinstance(exc, OSError):
                message = exc.strerror or type(exc).__name__
            errors.append({"path": str(path), "error": message})

    linked = set()
    pending = [(Path(), "other")]
    while pending:
        folder, parent = pending.pop()
        try:
            with os.scandir(root / folder) as stream:
                entries = list(stream)
        except OSError as exc:
            error(folder, exc)
            continue
        group = category(folder, entries, parent)
        counts = categories[group]
        children = []
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as exc:
                error(folder / entry.name, exc)
                continue
            mode = info.st_mode
            if stat.S_ISLNK(mode):
                skipped["symlinks"] += 1
            elif info.st_dev != base.st_dev or (
                stat.S_ISDIR(mode) and os.path.ismount(entry.path)
            ):
                skipped["mounts"] += 1
            elif stat.S_ISDIR(mode):
                children.append(folder / entry.name)
            elif not stat.S_ISREG(mode):
                skipped["special"] += 1
            elif info.st_nlink > 1 and info.st_ino in linked:
                skipped["hardlinks"] += 1
            else:
                if info.st_nlink > 1:
                    linked.add(info.st_ino)
                counts["files"] += 1
                counts["logical_bytes"] += info.st_size
                if allocated:
                    counts["allocated_bytes"] += info.st_blocks * 512
        # Assign each hard link to the first directory in a stable walk.
        pending.extend((child, group) for child in sorted(children, reverse=True))

    total = {
        key: sum(row[key] for row in categories.values()) if value is not None else None
        for key, value in categories["other"].items()
    }
    physical = None
    if btrfs:
        try:
            require(not skipped["mounts"], "skipped btrfs to avoid crossing mounts")
            require(not error_count, "skipped btrfs after incomplete directory scan")
            physical = extents(root)
        except (OSError, ValueError) as exc:
            error("btrfs", exc)
    disk = shutil.disk_usage(root)
    return {
        "capacity_bytes": disk.total,
        "free_bytes": disk.free,
        "required_free_bytes": math.ceil(required),
        "enough_free": disk.free >= required,
        "complete": error_count == 0,
        "total": total,
        "categories": categories,
        "skipped": skipped,
        "error_count": error_count,
        "errors": errors,
        "btrfs": physical,
    }
